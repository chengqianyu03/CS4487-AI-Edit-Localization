import argparse
import copy
import csv
import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image
from scipy import ndimage
from torch import nn
from torch.nn import functional as F

import train_detective_sam as sam_task
from champion_run import set_keep_awake
from detective_sam import prediction_inputs
from localization.data import Record, YCBCR_VALID_LUT, decode_rle, encode_rle, read_records
from localization.ema import ModelEMA
from localization.models.base import SegmentationModel
from localization.training import binary_metrics
from small_boundary_trial import (ROOT, RUNS, SEED, SMALL, SPLITS, THRESHOLD, V1_TRIAL, load_frozen,
                                  native_samples, paired_head_metrics, refined_probability)


RADIUS = 5
GRID = np.array([(dy, dx) for dy in range(-2, 3) for dx in range(-2, 3) if (dy, dx) != (0, 0)])
RADII = (1, 3, 7)
TRAIN_IMAGES, FOLDS, POINTS, EPOCHS = 480, 3, 1024, 10
TRIAL = RUNS / "deadline_sam_native_v1"
SAM_RUN = RUNS / "detective_sam_cityu_decoder"
FORMAT = "cityu-native-fusion-v1"


def editable(mask):
    size = 2 * RADIUS + 1
    return np.flatnonzero(ndimage.maximum_filter(mask, size=size, mode="nearest") !=
                          ndimage.minimum_filter(mask, size=size, mode="nearest"))


def evidence(rgb, raw, prior, incumbent, sam, indices):
    height, width = raw.shape
    rows, cols = np.unravel_index(indices, raw.shape)
    center = rgb[rows, cols]
    color = center.astype(np.float32) / 255.0
    anchor = incumbent[rows, cols]
    vectors = [anchor, raw[rows, cols], prior[rows, cols], sam[rows, cols], *color.T,
               ~YCBCR_VALID_LUT[tuple(center.T)], ((center > 0) & (center < 255)).all(axis=1)]
    for radius in RADII:
        near_rows = np.clip(rows[:, None] + radius * GRID[:, 0], 0, height - 1)
        near_cols = np.clip(cols[:, None] + radius * GRID[:, 1], 0, width - 1)
        patch = rgb[near_rows, near_cols]
        invalid = ~YCBCR_VALID_LUT[patch[..., 0], patch[..., 1], patch[..., 2]]
        observable = ((patch > 0) & (patch < 255)).all(axis=2)
        neighbor = incumbent[near_rows, near_cols]
        inside = neighbor >= 0.5
        distance = np.abs(patch.astype(np.float32) / 255.0 - color[:, None, :]).mean(axis=2)
        vectors.extend((invalid.mean(1), observable.mean(1), inside.mean(1), neighbor.mean(1),
                        (invalid & inside).sum(1) / inside.sum(1).clip(1),
                        (invalid & ~inside).sum(1) / (~inside).sum(1).clip(1),
                        np.where(inside, distance, 1.0).min(1), np.where(~inside, distance, 1.0).min(1)))
        for sharpness in (12.0, 64.0):
            similarity = 1.0 / (1.0 + (sharpness * distance) ** 2)
            similarity /= similarity.sum(1, keepdims=True)
            vectors.extend(((similarity * neighbor).sum(1), (similarity * invalid).sum(1)))
        if radius == 1:
            vectors.extend((*invalid.T, *inside.T, *distance.T))
    return np.stack(vectors, axis=1).astype(np.float32, copy=False)


class FusionHead(SegmentationModel):
    def __init__(self, features):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(features, 96), nn.LayerNorm(96), nn.SiLU(), nn.Dropout(0.1),
                                 nn.Linear(96, 48), nn.SiLU(), nn.Linear(48, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, values):
        anchor = torch.logit(values[:, 0], eps=1e-6).clamp(-3.5, 3.5)
        if self.training:
            semantic = torch.where(torch.rand_like(values[:, 3:4]) < 0.20, 0.5, values[:, 3:4])
            values = torch.cat((values[:, :3], semantic, values[:, 4:]), dim=1)
        return anchor + 5.0 * self.net(2.0 * values - 1.0).squeeze(1).tanh()


def sources(device, need_sam=True):
    dino, head = load_frozen(device)
    if not need_sam:
        return dino, head, None, None
    saved = torch.load(SAM_RUN / "best.pt", map_location="cpu", weights_only=True)
    sam = sam_task.restore_model(saved, sam_task.REPO, device)
    return dino, head, sam, sam_task.Inputs()


@torch.inference_mode()
def frozen_maps(records, models, device, label):
    dino, head, sam, preprocessing = models
    blind = [replace(record, annotation="", fraction=0.0) for record in records]
    for record, rgb, raw, prior, indices in native_samples(blind, dino, device, label):
        anchor = refined_probability(head, rgb, raw, prior, indices, device)
        mask = anchor >= THRESHOLD
        band = editable(mask) if sam is not None else np.empty(0, dtype=np.int64)
        if band.size:
            image, streams, size, _ = preprocessing.image(record.path)
            logits = sam_task.forward(sam, image, streams, device)
            small = logits[0, 0].sigmoid().cpu().numpy()
            if not np.isfinite(small).all():
                raise ValueError(f"Nonfinite SAM probabilities: {record.image_id}")
            semantic = np.asarray(Image.fromarray(small).resize(size, Image.Resampling.BILINEAR))
        else:
            semantic = np.broadcast_to(np.float32(0.5), mask.shape)
        yield record, mask, band, (rgb, raw, prior, anchor, semantic)


def input_hashes():
    files = (RUNS / SMALL / "best.pt", V1_TRIAL / "head.pt", SAM_RUN / "best.pt")
    hashes = {}
    for path in files:
        with path.open("rb") as stream:
            hashes[path.relative_to(ROOT).as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
    return hashes


def study_inputs(smoke):
    all_records = {item.image_id: item for item in read_records(ROOT / "dataset", "train")}
    splits = [json.loads((folder / "split.json").read_text(encoding="utf-8"))
              for folder in (RUNS / SPLITS[0], RUNS / SMALL, SAM_RUN)]
    if any(set(split["train"]) & set(split["validation"]) for split in splits):
        raise ValueError("A source model has overlapping train and validation IDs")
    fit_pool = set.intersection(*(set(split["train"]) for split in splits))
    holdout = set.intersection(*(set(split["validation"]) for split in splits))
    old = json.loads((V1_TRIAL / "report.json").read_text(encoding="utf-8"))
    primary = {row["id"] for row in old["rows"]}
    reference_rows = json.loads((RUNS / "small_boundary_trial_v1_1280" / "report.json").read_text(encoding="utf-8"))["rows"]
    reference = {row["id"]: row["incumbent"] for row in reference_rows}
    if (len(reference_rows) != 500 or len(reference) != 500 or set(reference) != holdout or fit_pool & holdout
            or len(primary) != 251 or not primary <= holdout or set(old["fit_ids"]) & holdout):
        raise ValueError("Expected the exact shared 500-image incumbent holdout")
    rng = np.random.default_rng(SEED)
    chosen = rng.choice(sorted(fit_pool - set(old["fit_ids"])), 12 if smoke else TRAIN_IMAGES, replace=False)
    fit = [all_records[key] for key in chosen]
    folds = {}
    ranked = sorted(fit, key=lambda record: record.fraction)
    for start in range(0, len(ranked), FOLDS):
        for record, fold in zip(ranked[start:start + FOLDS], rng.permutation(FOLDS)):
            folds[record.image_id] = int(fold)
    keys = list(reference)
    if smoke:
        keys = [key for key in keys if key in primary][:3] + [key for key in keys if key not in primary][:3]
    return fit, folds, [all_records[key] for key in keys], reference, primary


def cache_samples(records, folds, models, device):
    rng = np.random.default_rng(SEED)
    values, labels, weights, groups = [], [], [], []
    annotations = {record.image_id: record.annotation for record in records}
    for record, mask, band, maps in frozen_maps(records, models, device, "[cache: frozen DINO + SAM2]"):
        if not band.size:
            continue
        part = rng.choice(band, min(POINTS, band.size), replace=False)
        truth = decode_rle(annotations[record.image_id], record.height, record.width).astype(bool)
        union = max(1, np.count_nonzero(truth | mask))
        importance = np.clip(band.size / union, 0.03, 2.0) / len(part)
        values.append(evidence(*maps, part))
        labels.append(truth.ravel()[part].astype(np.float32))
        weights.append(np.full(len(part), importance, dtype=np.float32))
        groups.append(np.full(len(part), folds[record.image_id], dtype=np.uint8))
    if not groups or len(set(int(part[0]) for part in groups)) != FOLDS:
        raise ValueError("Missing boundary pixels in one or more training folds")
    return tuple(torch.from_numpy(np.concatenate(parts)).to(device) for parts in (values, labels, weights, groups))


def train_fold(cache, fold, device, smoke):
    features, targets, weights, groups = cache
    torch.manual_seed(SEED + fold)
    head = FusionHead(features.shape[1]).to(device).train()
    ema = ModelEMA(head, 0.98)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.0015, weight_decay=0.005)
    train = torch.where(groups != fold)[0]
    valid = torch.where(groups == fold)[0]
    normalizer = weights[train].mean()
    epochs = 2 if smoke else EPOCHS
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.00015)
    for _ in range(epochs):
        for batch in train[torch.randperm(len(train), device=device)].split(4096):
            logits = head(features[batch])
            loss = (F.binary_cross_entropy_with_logits(logits, targets[batch], reduction="none") * weights[batch] / normalizer).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 2.0, error_if_nonfinite=True)
            optimizer.step()
            ema.update(head)
        scheduler.step()
    head.load_trainable_state(ema.shadow)
    head.eval()
    with torch.inference_mode():
        total = sum((F.binary_cross_entropy_with_logits(head(features[batch]), targets[batch], reduction="none") * weights[batch]).sum()
                    for batch in valid.split(4096))
    diagnostics = {"fold": fold, "train_points": len(train), "oof_points": len(valid), "ema_updates": ema.updates,
                   "oof_point_bce": float(total / weights[valid].sum())}
    print(json.dumps(diagnostics), flush=True)
    return head, diagnostics


@torch.inference_mode()
def band_scores(models, band, maps, device, *, neutral_check=False):
    for start in range(0, len(band), 4096):
        part = band[start:start + 4096]
        values = torch.from_numpy(evidence(*maps, part)).to(device)
        logits = torch.stack([model(values) for model in models]).mean(0)
        neutral_logits = None
        if neutral_check:
            values[:, 3] = 0.5
            neutral_logits = torch.stack([model(values) for model in models]).mean(0).cpu().numpy()
        yield part, logits.cpu().numpy(), neutral_logits


def corrected_mask(models, mask, band, maps, device, *, neutral_check=False):
    corrected = mask.copy(order="C")
    neutral = mask.copy(order="C") if neutral_check else None
    for part, logits, neutral_logits in band_scores(models, band, maps, device, neutral_check=neutral_check):
        corrected.ravel()[part] = logits >= 0
        if neutral is not None:
            neutral.ravel()[part] = neutral_logits >= 0
    return corrected, neutral


def validation(records, reference, primary, sources_, heads, device):
    annotations = {record.image_id: record.annotation for record in records}
    rows = []
    for record, mask, band, maps in frozen_maps(records, sources_, device, "[paired: incumbent vs fusion]"):
        candidate, neutral = corrected_mask(heads, mask, band, maps, device, neutral_check=True)
        truth = decode_rle(annotations[record.image_id], record.height, record.width).astype(bool)
        row = {"id": record.image_id, "band_pixels": len(band), "changed_pixels": int((candidate != mask).sum())}
        for name, prediction in (("incumbent", mask), ("refined", candidate), ("sam_neutral", neutral)):
            iou, recall = binary_metrics(int(np.count_nonzero(prediction & truth)), int(prediction.sum()), int(truth.sum()))
            row[name] = {"iou": iou, "recall": recall}
        if max(abs(row["incumbent"][key] - reference[record.image_id][key]) for key in ("iou", "recall")) > 1e-5:
            raise ValueError(f"Incumbent reproduction failed on {record.image_id}")
        rows.append(row)
    overall = paired_head_metrics(rows)
    first = paired_head_metrics([row for row in rows if row["id"] in primary])
    second = paired_head_metrics([row for row in rows if row["id"] not in primary])
    gate = (len(rows) == 500 and overall["delta_miou"] >= 0.0005 and overall["ci95"][0] > 0
            and overall["delta_recall"] >= -0.0003 and overall["without_top_five"] > 0
            and min(first["delta_miou"], second["delta_miou"]) > 0)
    return rows, {"approved": bool(gate), "all": overall, "primary_251": first, "secondary_249": second,
                  "means": {tag: {metric: float(np.mean([row[tag][metric] for row in rows])) for metric in ("iou", "recall")}
                            for tag in ("incumbent", "refined", "sam_neutral")}}


def run(smoke, device):
    if not smoke and TRIAL.exists() and any(TRIAL.iterdir()):
        raise FileExistsError(f"Existing trial retained: {TRIAL}")
    started = perf_counter()
    fit, folds, held, reference, primary = study_inputs(smoke)
    models = sources(device)
    cache = cache_samples(fit, folds, models, device)
    feature_count = cache[0].shape[1]
    heads, diagnostics = zip(*(train_fold(cache, fold, device, smoke) for fold in range(FOLDS)))
    del cache
    rows, report = validation(held, reference, primary, models, heads, device)
    report.update(n_fit=len(fit), n_validation=len(held), seconds=perf_counter()-started, fold_diagnostics=diagnostics)
    print(json.dumps(report, indent=2), flush=True)
    if not smoke:
        TRIAL.mkdir(parents=True, exist_ok=True)
        with (TRIAL / "report.json").open("x", encoding="utf-8") as stream:
            json.dump({**report, "fit_folds": folds, "rows": rows}, stream, indent=2)
        torch.save({"format": FORMAT, "approved": report["approved"], "features": feature_count, "sources": input_hashes(),
                    "heads": [head.trainable_state() for head in heads]}, TRIAL / "fusion.pt")
    return report["approved"]


def test_records(data, images):
    if images is None:
        return read_records(data, "test")
    records = []
    for image_id, path, _ in prediction_inputs(None, images):
        with Image.open(path) as image:
            width, height = image.size
        records.append(Record(image_id, "", height, width, path, 0.0))
    return records


def export(data, images, output, device):
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    payload = torch.load(TRIAL / "fusion.pt", map_location="cpu", weights_only=True)
    if payload["format"] != FORMAT or payload["sources"] != input_hashes():
        raise ValueError("Upstream weights or fusion format differ from the validated trial")
    approved = payload["approved"]
    print(f"Exporting {'validated hybrid' if approved else 'UNCHANGED 0.96644 incumbent (gate failed)'}", flush=True)
    heads = []
    if approved:
        for state in payload["heads"]:
            head = FusionHead(payload["features"]).to(device).eval()
            head.load_trainable_state(state)
            heads.append(head)
    records = test_records(data, images)
    rows = []
    for record, mask, band, maps in frozen_maps(records, sources(device, approved), device, "[deadline export]"):
        if approved:
            mask, _ = corrected_mask(heads, mask, band, maps, device)
        if mask.shape != (record.height, record.width):
            raise ValueError(f"Native shape mismatch for {record.image_id}")
        rows.append((record.image_id, encode_rle(mask, "column")))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("ID", "Predicted"))
        writer.writerows(rows)
    print(f"Wrote {len(rows)} masks to {output}")


def main():
    parser = argparse.ArgumentParser(description="Fixed native-evidence/DINO/SAM2 challenger with a paired deployment gate.")
    commands = parser.add_subparsers(dest="command", required=True)
    trial = commands.add_parser("trial")
    trial.add_argument("--smoke", action="store_true", help="Exercise 12 fit and 6 held-out images; write nothing.")
    trial.add_argument("--export-if-better", action="store_true", help="Generate a new public CSV only if the fixed gate passes.")
    predict = commands.add_parser("predict")
    source = predict.add_mutually_exclusive_group()
    source.add_argument("--images", type=Path, help="Hidden flat image directory. Filename stems are IDs.")
    source.add_argument("--data", type=Path, default=ROOT / "dataset", help="Competition-layout dataset root.")
    predict.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("This locked pipeline requires a BF16-capable CUDA GPU")
    device = torch.device("cuda")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    set_keep_awake(True)
    try:
        if args.command == "predict":
            export(args.data, args.images, args.output, device)
        elif run(args.smoke, device) and not args.smoke and args.export_if_better:
            export(ROOT / "dataset", None, ROOT / "submissions" / "deadline_dino_sam2_native_f3_ema_web.csv", device)
    finally:
        set_keep_awake(False)


if __name__ == "__main__":
    main()