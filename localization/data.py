import csv
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from PIL import Image, ImageEnhance
from torch import Tensor
from torch.utils.data import Dataset

PIXEL_MEAN = (123.675, 116.28, 103.53)


def _build_ycbcr_valid_lut() -> NDArray[np.bool_]:
    y = np.arange(256, dtype=np.float32)[:, None, None]
    cb = np.arange(256, dtype=np.float32)[None, :, None] - 128.0
    cr = np.arange(256, dtype=np.float32)[None, None, :] - 128.0
    r = np.clip(np.round(y + 1.402 * cr), 0, 255).astype(np.int32)
    g = np.clip(np.round(y - 0.344136 * cb - 0.714136 * cr), 0, 255).astype(np.int32)
    b = np.clip(np.round(y + 1.772 * cb), 0, 255).astype(np.int32)
    lut = np.zeros((256, 256, 256), dtype=np.bool_)
    lut[r, g, b] = True
    return lut


YCBCR_VALID_LUT = _build_ycbcr_valid_lut()


def native_forensic_channels(rgb_native: Image.Image, size_wh: tuple[int, int]) -> Tensor:
    """Extract native-resolution YCbCr gamut & saturation observability before resizing."""
    arr = np.asarray(rgb_native)
    inv_u8 = (~YCBCR_VALID_LUT[arr[..., 0], arr[..., 1], arr[..., 2]]).view(np.uint8) * 255
    unc_u8 = ((arr[..., 0] > 0) & (arr[..., 0] < 255) & (arr[..., 1] > 0) & (arr[..., 1] < 255) & (arr[..., 2] > 0) & (arr[..., 2] < 255)).view(np.uint8) * 255
    del arr
    inv_box = np.asarray(
        Image.fromarray(inv_u8).resize(size_wh, Image.Resampling.BOX), dtype=np.float32
    ) / 255.0
    del inv_u8
    unc_box = np.asarray(
        Image.fromarray(unc_u8).resize(size_wh, Image.Resampling.BOX), dtype=np.float32
    ) / 255.0
    del unc_u8
    inv_rate = np.where(unc_box > 0.05, np.clip(inv_box / np.maximum(unc_box, 0.05), 0.0, 1.0), 0.0)
    return torch.from_numpy(np.stack((inv_box, inv_rate, unc_box), axis=0))


def rle_runs(annotation: str, height: int, width: int) -> NDArray[np.int64]:
    if height < 1 or width < 1:
        raise ValueError("Mask dimensions must be positive.")
    values = np.array([int(token) for token in annotation.split()], dtype=np.int64)
    if values.size % 2:
        raise ValueError("RLE must contain start/length pairs.")
    pairs = values.reshape(-1, 2)
    if pairs.size:
        starts, lengths = pairs[:, 0], pairs[:, 1]
        if np.any(starts < 1) or np.any(lengths < 1):
            raise ValueError("RLE starts and lengths must be positive.")
        if np.any(starts > height * width) or np.any(lengths > height * width):
            raise ValueError("RLE run exceeds mask dimensions.")
        ends = starts + lengths - 1
        if np.any(ends > height * width) or np.any(starts[1:] <= ends[:-1]):
            raise ValueError("RLE runs must be ordered, non-overlapping and within the mask.")
    return pairs


def decode_rle(annotation: str, height: int, width: int) -> NDArray[np.uint8]:
    flat = np.zeros(height * width, dtype=np.uint8)
    for start, length in rle_runs(annotation, height, width):
        flat[start - 1:start - 1 + length] = 1
    return flat.reshape((height, width), order="F")


def encode_rle(mask: NDArray[np.uint8], order: str) -> str:
    if mask.ndim != 2 or not np.isin(mask, (0, 1)).all():
        raise ValueError("Expected a two-dimensional binary mask.")
    if order not in ("column", "row"):
        raise ValueError("RLE order must be explicitly set to column or row.")
    flat = mask.flatten(order="F" if order == "column" else "C")
    edges = np.flatnonzero(np.diff(np.concatenate(([0], flat, [0])))) + 1
    edges[1::2] -= edges[::2]
    return " ".join(map(str, edges))


@dataclass(frozen=True)
class Record:
    image_id: str
    annotation: str
    height: int
    width: int
    path: Path
    fraction: float


def read_records(root: Path, split: str) -> list[Record]:
    if split not in ("train", "test"):
        raise ValueError("Split must be train or test.")
    csv.field_size_limit(2_147_483_647)
    records = []
    seen = set()
    with (root / f"{split}.csv").open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"ID", "annotation", "height", "width"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"{split}.csv is missing required columns: {required}")
        for row in reader:
            image_id = row["ID"]
            if not image_id or image_id in seen:
                raise ValueError(f"Empty or duplicate image ID: {image_id!r}")
            if Path(image_id).name != image_id or "/" in image_id or "\\" in image_id:
                raise ValueError(f"Invalid image ID: {image_id!r}")
            seen.add(image_id)
            h, w = int(row["height"]), int(row["width"])
            annotation = row["annotation"].strip()
            pairs = rle_runs(annotation, h, w)
            if split == "test" and annotation:
                raise ValueError(f"Unexpected public-test annotation for {image_id}.")
            path = root / split / "images" / f"{image_id}.webp"
            if not path.is_file():
                raise FileNotFoundError(path)
            records.append(Record(image_id, annotation, h, w, path, float(pairs[:, 1].sum()) / (h * w)))
    if not records:
        raise ValueError(f"No records found in {split}.csv.")
    return records


def split_records(
    records: list[Record], validation_fraction: float, seed: int, fold: int = 0
) -> tuple[list[Record], list[Record]]:
    if not 0 < validation_fraction < 1:
        raise ValueError("Validation fraction must be between zero and one.")
    num_folds = max(2, round(1.0 / validation_fraction))
    if not 0 <= fold < num_folds:
        raise ValueError(f"Fold index must be in [0, {num_folds - 1}].")
    bins: dict[int, list[Record]] = {}
    for record in records:
        bucket = sum(record.fraction >= edge for edge in (0.01, 0.05, 0.2, 0.5))
        bins.setdefault(bucket, []).append(record)
    rng = random.Random(seed)
    train, validation = [], []
    for bucket in sorted(bins):
        group = bins[bucket].copy()
        rng.shuffle(group)
        count = round(len(group) * validation_fraction)
        start = min(fold * count, max(0, len(group) - count))
        end = start + count
        validation.extend(group[start:end])
        train.extend(group[:start] + group[end:])
    if not train or not validation:
        raise ValueError("Split produced an empty training or validation set.")
    return train, validation


class SegmentationDataset(Dataset[dict[str, Tensor]]):
    def __init__(
        self, records: list[Record], image_size: int, augment: bool, seed: int,
        augmentation: str = "light",
    ) -> None:
        if augmentation not in ("none", "geometry", "light", "strong"):
            raise ValueError(f"Unknown augmentation policy: {augmentation}")
        self.records = records
        self.image_size = image_size
        self.augment = augment
        self.seed = seed
        self.epoch = 0
        self.augmentation = augmentation

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        record = self.records[index]
        rng = random.Random(self.seed + self.epoch * len(self) + index)
        scale = self.image_size / max(record.height, record.width)
        h = max(1, round(record.height * scale))
        w = max(1, round(record.width * scale))
        with Image.open(record.path) as source:
            if source.size != (record.width, record.height):
                raise ValueError(f"CSV/image dimension mismatch: {record.image_id}")
            rgb_native = source.convert("RGB")
            forensic_hw = native_forensic_channels(rgb_native, (w, h))
            rgb = rgb_native.resize((w, h), Image.Resampling.BILINEAR)
        if self.augment and self.augmentation in ("light", "strong") and rng.random() < 0.5:
            for enhancer in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
                rgb = enhancer(rgb).enhance(rng.uniform(0.88, 1.12))
        pixels = torch.from_numpy(np.array(rgb, dtype=np.float32)).permute(2, 0, 1) / 255.0
        image = torch.tensor(PIXEL_MEAN).reshape(3, 1, 1).div(255.0)
        image = image.expand(3, self.image_size, self.image_size).clone()
        image[:, :h, :w] = pixels
        forensic = torch.zeros(3, self.image_size, self.image_size)
        forensic[:, :h, :w] = forensic_hw
        target = torch.zeros(1, self.image_size, self.image_size)
        valid = torch.zeros_like(target)
        valid[:, :h, :w] = 1
        mask_u8 = decode_rle(record.annotation, record.height, record.width)
        mask_u8 *= 255
        mask = Image.fromarray(mask_u8).resize((w, h), Image.Resampling.BOX)
        del mask_u8
        target[:, :h, :w] = torch.from_numpy(np.asarray(mask, dtype=np.float32)) / 255.0
        if self.augment and self.augmentation != "none":
            if rng.random() < 0.5:
                image, forensic, target, valid = (
                    tensor.flip(-1) for tensor in (image, forensic, target, valid)
                )
            if rng.random() < (0.25 if self.augmentation == "strong" else 0.2):
                image, forensic, target, valid = (
                    tensor.flip(-2) for tensor in (image, forensic, target, valid)
                )
        return {
            "image": image, "forensic": forensic, "target": target, "valid": valid,
            "index": torch.tensor(index), "resized_hw": torch.tensor((h, w)),
        }
