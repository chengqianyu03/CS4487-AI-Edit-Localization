import argparse
import csv
import hashlib
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

from localization.data import Record, SegmentationDataset, encode_rle, read_records
from localization.models import build_model
from localization.models.adn import DINOV2_SMALL_REVISION, dinov2_repo
from localization.training import autocast_context, forward_model, original_probabilities


ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "dino_small_096_inference.pt"
WEIGHTS_SHA = "c1b76a7f79da2d5ca7bad7248aefeaab1daab11b3c4325a0b84b0e94735b997f"
DINO_FILE = "dinov2_vits14_pretrain.pth"
DINO_SHA = "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9"
SOURCE_SHA = "2c20f583de9311c2e4f0aac31cdd0c60b0d78fb98615ca5e3871a9dcbb9a62e1"
SIDE, THRESHOLD = 672, 0.35
ARCH = "dinov2_vits14"


def verify_file(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch: {path}")


def source_matches(repo):
    if not (repo / "hubconf.py").is_file():
        return False
    digest = hashlib.sha256()
    files = [repo / "hubconf.py", *(repo / "dinov2").rglob("*.py")]
    for path in sorted(files, key=lambda file: file.relative_to(repo).as_posix()):
        name = path.relative_to(repo).as_posix().encode()
        content = path.read_bytes().replace(b"\r\n", b"\n")
        digest.update(name + b"\0" + hashlib.sha256(content).digest())
    return digest.hexdigest() == SOURCE_SHA


def verify_assets(download=False):
    verify_file(WEIGHTS, WEIGHTS_SHA)
    if not source_matches(dinov2_repo(ARCH)) and download:
        torch.hub.load(f"facebookresearch/dinov2:{DINOV2_SMALL_REVISION}", ARCH, pretrained=False,
                       trust_repo=True, skip_validation=True)
    if not source_matches(dinov2_repo(ARCH)):
        raise ValueError("Pinned DINOv2 source not found; run prepare and check DINOV2_REPO.")
    base = Path(torch.hub.get_dir()) / "checkpoints" / DINO_FILE
    if download and not base.exists():
        base.parent.mkdir(parents=True, exist_ok=True)
        site = f"https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/{DINO_FILE}"
        torch.hub.download_url_to_file(site, str(base), hash_prefix=DINO_SHA)
    verify_file(base, DINO_SHA)


def load_model(device):
    state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    if state["format"] != "cityu-dino-small-096-inference-v1":
        raise ValueError("Expected the published baseline EMA checkpoint.")
    model = build_model(**{**state["config"], "image_size": SIDE}, pretrained=True)
    model.load_trainable_state(state["ema"])
    return model.to(device).eval()


def image_records(folder):
    types = {".webp", ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    items = sorted(path for path in folder.iterdir() if path.is_file() and path.suffix.lower() in types)
    if not items or len({path.stem for path in items}) != len(items):
        raise ValueError("Expected at least one image and unique filename stems.")
    records = []
    for path in items:
        with Image.open(path) as image:
            width, height = image.size
        records.append(Record(path.stem, "", height, width, path, 0.0))
    return records


@torch.inference_mode()
def predict(records, model, device):
    loader = DataLoader(SegmentationDataset(records, SIDE, False, 4487), batch_size=1)
    amp = "bf16" if device.type == "cuda" else "off"
    for record, batch in tqdm(zip(records, loader), total=len(records), desc="[DINO Small 672]"):
        with autocast_context(device, amp):
            logits = forward_model(model, batch, device)
        probability = original_probabilities(logits, batch["resized_hw"][0], record, THRESHOLD)
        mask = (probability >= THRESHOLD).to(torch.uint8).cpu().numpy()
        yield record.image_id, encode_rle(mask, "column")


def main():
    parser = argparse.ArgumentParser(description="Single-checkpoint DINOv2-S/14 baseline (historic public 0.96245).")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare", help="Download and verify the generic DINOv2 dependencies.")
    commands.add_parser("verify", help="Verify the checkpoint and cached dependencies offline.")
    prediction = commands.add_parser("predict")
    source = prediction.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", type=Path, help="Competition directory containing test.csv.")
    source.add_argument("--images", type=Path, help="Flat image directory with unique filename stems.")
    prediction.add_argument("--output", type=Path, required=True)
    prediction.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if args.command != "predict":
        verify_assets(download=args.command == "prepare")
        print("Verified the baseline checkpoint, generic DINOv2 weights and pinned DINOv2 source.")
        return
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    device = torch.device(args.device)
    if device.type == "cuda" and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        parser.error("The reference CUDA recipe needs BF16; use --device cpu for FP32 inference.")
    verify_assets()
    records = read_records(args.data, "test") if args.data else image_records(args.images)
    rows = list(predict(records, load_model(device), device))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("ID", "Predicted"))
        writer.writerows(rows)
    print(f"Wrote {len(rows)} native masks to {args.output}")


if __name__ == "__main__":
    main()