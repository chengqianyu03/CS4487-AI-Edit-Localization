import argparse
import ctypes
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from types import MethodType

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from tqdm import tqdm

from detective_sam import REPO, ROOT, evaluate, export_csv, native_mask, native_scores, prediction_inputs, validation_inputs
from localization.data import decode_rle, read_records
from setup_detective_sam import BASE, BASE_SHA, HF_REVISION


SPLIT = ROOT / "runs" / "adn_dinov2_s_s784_aug-light_r8_ema" / "split.json"
RUN = ROOT / "runs" / "detective_sam_cityu"
SIZE = 512
FORMAT = "detective-sam-cityu-v1"


def training_split(records, split):
    by_id = {item.image_id: item for item in records}
    train, valid = split["train"], split["validation"]
    if (len(train) != 4500 or len(valid) != 500 or len(set(train)) != len(train) or len(set(valid)) != len(valid)
            or set(train) & set(valid) or set(train) | set(valid) != by_id.keys()):
        raise ValueError("Expected the disjoint 4500/500 split covering exactly the competition training manifest")
    return [by_id[key] for key in train], [by_id[key] for key in valid]


def live_position(block, batch_size, height, width):
    return block._generate_pos_encoding(height, width).expand(batch_size, -1, -1, -1)


def trainable_modules(model, tune_decoder):
    modules = {"adapters": model.adapters, "mask_adapter": model.mask_adapter}
    if tune_decoder:
        modules["decoder"] = model.decoder
    return modules


def build_model(repo, device, tune_decoder):
    repo = repo.resolve()
    if not (repo / BASE).is_file() or not (repo / "detectivesam_inference" / "models" / "forgerylocalizer.py").is_file():
        raise FileNotFoundError("Missing SAM2 base or architecture. Run setup_detective_sam.py --checkpoint base-only first.")
    sys.path.insert(0, str(repo))
    from detectivesam_inference.models.forgerylocalizer import ForgeryLocalizer
    from detectivesam_inference.runtime import initialize_sam2_config

    initialize_sam2_config(repo / "sam2configs")
    model = ForgeryLocalizer(sam_config="sam2.1_hiera_b+.yaml", sam_checkpoint=str(repo / BASE),
                             prompt_dim=64, downscale=16, dropout_rate=0.2, max_streams=2,
                             output_resolution=(SIZE, SIZE), device=str(device)).to(device)
    coarse = model.mask_adapter.coarse_processor
    coarse._get_positional_encoding = MethodType(live_position, coarse)
    model.requires_grad_(False)
    for module in trainable_modules(model, tune_decoder).values():
        module.requires_grad_(True)
    return model.eval()


class Inputs:
    def __init__(self):
        from detectivesam_inference.dataset import build_streams
        from sam2.utils.transforms import SAM2Transforms
        from torchvision.transforms.functional import to_tensor

        self.streams = build_streams
        self.normalize = SAM2Transforms(resolution=SIZE, mask_threshold=0.0).transforms
        self.to_tensor = to_tensor

    def image(self, path, seed=None):
        with Image.open(path) as source:
            size_wh = source.size
            image = source.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR)
        if seed is None:
            seed = int.from_bytes(hashlib.blake2s(image.tobytes(), digest_size=4).digest(), "little")
            flip = False
        else:
            flip = bool(np.random.default_rng(seed).integers(2))
        if flip:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        streams = self.streams(image, "gaussian_blur/gaussian_noise", 0.75, seed)
        return self.normalize(self.to_tensor(image)), [self.normalize(stream) for stream in streams], size_wh, flip


def soft_target(record, size_wh, flip):
    if size_wh != (record.width, record.height):
        raise ValueError(f"{record.image_id}: native image dimensions do not match the training manifest")
    truth = Image.fromarray(decode_rle(record.annotation, record.height, record.width).astype(np.float32))
    target = truth.resize((SIZE, SIZE), Image.Resampling.BOX)
    if flip:
        target = target.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    return torch.from_numpy(np.array(target))[None, None]


def forward(model, image, streams, device):
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        logits = model(image.unsqueeze(0).to(device), [stream.unsqueeze(0).to(device) for stream in streams])
    if logits.shape != (1, 1, SIZE, SIZE):
        raise ValueError(f"Unexpected DetectiveSAM output: {logits.shape}")
    return logits.float()


def objective(logits, target):
    probability = logits.sigmoid()
    dice = (2 * (probability * target).sum() + 1) / (probability.sum() + target.sum() + 1)
    return F.binary_cross_entropy_with_logits(logits, target) + (1 - dice)


@torch.inference_mode()
def predict_image(model, inputs, device, path):
    image, streams, size_wh, _ = inputs.image(path)
    logits = forward(model, image, streams, device)
    return native_mask(logits[0, 0].sigmoid().cpu().numpy(), size_wh)


def make_optimizer(model, args):
    groups = [{"params": module.parameters(), "lr": args.decoder_lr if name == "decoder" else args.lr}
              for name, module in trainable_modules(model, args.tune_decoder).items()]
    return torch.optim.AdamW(groups, weight_decay=0.01)


def train_epoch(model, inputs, optimizer, records, args, epoch, device):
    model.eval()
    model.adapters.train()
    model.mask_adapter.train()
    torch.manual_seed(args.seed + epoch)
    rng = np.random.default_rng([args.seed, epoch])
    scale = 0.1 + 0.45 * (1 + math.cos(math.pi * (epoch - 1) / max(1, args.epochs - 1)))
    for group, name in zip(optimizer.param_groups, trainable_modules(model, args.tune_decoder)):
        group["lr"] = scale * (args.decoder_lr if name == "decoder" else args.lr)
    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    order = rng.permutation(len(records))
    progress = tqdm(order, desc=f"Fit {epoch}/{args.epochs}", mininterval=3)
    for index, offset in enumerate(progress):
        record = records[offset]
        image, streams, size_wh, flip = inputs.image(record.path, int(rng.integers(2**31)))
        target = soft_target(record, size_wh, flip).to(device)
        loss = objective(forward(model, image, streams, device), target)
        total += loss.detach().item()
        window = min(args.accum, len(order) - (index // args.accum) * args.accum)
        (loss / window).backward()
        if (index + 1) % args.accum == 0 or index + 1 == len(order):
            torch.nn.utils.clip_grad_norm_((param for param in model.parameters() if param.requires_grad), 1.0, error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            progress.set_postfix(loss=f"{total / (index + 1):.4f}", refresh=False)
    return total / len(records)


def atomic_save(path, payload):
    temp = path.with_suffix(".pt.tmp")
    torch.save(payload, temp)
    os.replace(temp, path)


def pack_model(model, tune_decoder, epoch, miou):
    states = {name: {key: value.detach().cpu() for key, value in module.state_dict().items()}
              for name, module in trainable_modules(model, tune_decoder).items()}
    return {"format": FORMAT, "architecture_revision": HF_REVISION, "base_sha256": BASE_SHA, "size": SIZE,
            "tune_decoder": tune_decoder, "epoch": epoch, "miou": miou, "modules": states}


def restore_model(payload, repo, device):
    if (payload.get("format"), payload.get("architecture_revision"), payload.get("base_sha256"), payload.get("size")) != (
            FORMAT, HF_REVISION, BASE_SHA, SIZE):
        raise ValueError("Not a compatible course-trained DetectiveSAM checkpoint")
    model = build_model(repo, device, payload["tune_decoder"])
    modules = trainable_modules(model, payload["tune_decoder"])
    if modules.keys() != payload["modules"].keys():
        raise ValueError("Checkpoint module set does not match its declared training mode")
    for name, module in modules.items():
        module.load_state_dict(payload["modules"][name], strict=True)
    return model.eval()


def fit(args, device):
    run = args.run_dir or RUN.with_name(RUN.name + ("_decoder" if args.tune_decoder else "") + ("_smoke" if args.smoke else ""))
    args.epochs = args.epochs if args.epochs is not None else (1 if args.smoke else 12)
    if args.epochs < 1 or args.accum < 1 or min(args.lr, args.decoder_lr) <= 0 or args.seed < 0:
        raise ValueError("Epochs, accumulation and learning rates must be positive; seed must be nonnegative")
    if not args.resume and run.exists() and any(run.iterdir()):
        raise FileExistsError(f"{run} is not empty. Use --resume or a new --run-dir")
    split = json.loads(((run / "split.json") if args.resume else args.split).read_text(encoding="utf-8"))
    train, valid = training_split(read_records(args.data, "train"), split)
    if args.smoke:
        train, valid = train[:4], valid[:2]
    recipe = {key: getattr(args, key) for key in ("seed", "epochs", "accum", "lr", "decoder_lr", "tune_decoder", "smoke")}
    split_bytes = json.dumps([split["train"], split["validation"]], separators=(",", ":")).encode()
    recipe["split_sha256"] = hashlib.sha256(split_bytes).hexdigest()
    torch.manual_seed(args.seed)
    history, start, best = [], 1, -1.0
    if args.resume:
        payload = torch.load(run / "last.pt", map_location="cpu", weights_only=True)
        if payload["recipe"] != recipe:
            raise ValueError("Resume requires the original split and training options, including the total epoch count")
        start = payload["epoch"] + 1
        if start > args.epochs:
            print(f"Already completed {args.epochs} epochs: {run}")
            return
        model = restore_model(payload, args.repo, device)
        optimizer = make_optimizer(model, args)
        optimizer.load_state_dict(payload["optimizer"])
        history, best = payload["history"], payload["best_miou"]
        del payload
    else:
        model = build_model(args.repo, device, args.tune_decoder)
        optimizer = make_optimizer(model, args)
        run.mkdir(parents=True, exist_ok=True)
        with (run / "split.json").open("x", encoding="utf-8") as stream:
            json.dump(split, stream)
        atomic_save(run / "last.pt", {**pack_model(model, args.tune_decoder, 0, -1.0), "recipe": recipe,
                                     "optimizer": optimizer.state_dict(), "history": [], "best_miou": best})
    inputs = Inputs()
    print(f"{run} | train {len(train)}, val {len(valid)}, trainable {sum(p.numel() for p in model.parameters() if p.requires_grad):,} | {device}", flush=True)
    for epoch in range(start, args.epochs + 1):
        loss = train_epoch(model, inputs, optimizer, train, args, epoch, device)
        model.eval()
        scores = [native_scores(item, predict_image(model, inputs, device, item.path)) for item in tqdm(valid, desc="Native validation", mininterval=3)]
        miou, recall = np.mean(scores, axis=0).tolist()
        history.append({"epoch": epoch, "loss": loss, "miou": miou, "recall": recall})
        snapshot = pack_model(model, args.tune_decoder, epoch, miou)
        improved = miou > best
        if improved:
            best = miou
            atomic_save(run / "best.pt", snapshot)
        atomic_save(run / "last.pt", {**snapshot, "recipe": recipe, "optimizer": optimizer.state_dict(),
                                     "history": history, "best_miou": best})
        print(f"epoch {epoch}: loss={loss:.5f} native mIoU={miou:.6f} recall={recall:.6f} best={best:.6f}{' *' if improved else ''}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Train and deploy our own DetectiveSAM adapters from a generic SAM2.1 backbone.")
    modes = parser.add_subparsers(dest="mode", required=True)
    train = modes.add_parser("train")
    train.add_argument("--data", type=Path, default=ROOT / "dataset")
    train.add_argument("--split", type=Path, default=SPLIT)
    train.add_argument("--run-dir", type=Path)
    train.add_argument("--epochs", type=int, help="Total epochs; default 12, or 1 in smoke mode.")
    train.add_argument("--accum", type=int, default=4, help="Images per optimizer update; one image per forward.")
    train.add_argument("--seed", type=int, default=4487)
    train.add_argument("--lr", type=float, default=3e-4)
    train.add_argument("--decoder-lr", type=float, default=2e-5)
    train.add_argument("--tune-decoder", action="store_true", help="Also update the generic SAM mask decoder at its own LR.")
    train.add_argument("--resume", action="store_true", help="Resume last completed epoch with the same options.")
    train.add_argument("--smoke", action="store_true", help="4 fit / 2 validation images in a separate default run.")
    valid = modes.add_parser("validate", help="Compare our checkpoint to the archived v1 incumbent on the same 500 IDs.")
    valid.add_argument("--data", type=Path, default=ROOT / "dataset")
    predict = modes.add_parser("predict", help="Export predictions for a test manifest or an unseen image folder.")
    source = predict.add_mutually_exclusive_group()
    source.add_argument("--data", type=Path, default=ROOT / "dataset")
    source.add_argument("--images", type=Path)
    predict.add_argument("--output", type=Path, required=True)
    for command in (valid, predict):
        command.add_argument("--weights", type=Path, required=True, help="Our best.pt (not an external specialist detector).")
    for command in (train, valid, predict):
        command.add_argument("--repo", type=Path, default=REPO)
        command.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        parser.error("This CUDA recipe requires a BF16-capable GPU; use --device cpu otherwise")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if args.mode == "train":
        if os.name == "nt":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        try:
            fit(args, device)
        finally:
            if os.name == "nt":
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        return
    if args.mode == "predict" and args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    model = restore_model(torch.load(args.weights, map_location="cpu", weights_only=True), args.repo, device)
    inputs = Inputs()

    def predict_path(path):
        return predict_image(model, inputs, device, path)

    if args.mode == "predict":
        export_csv(predict_path, prediction_inputs(args.data, args.images), args.output)
    else:
        report = evaluate(predict_path, validation_inputs(args.data, None))
        print(json.dumps({key: value for key, value in report.items() if key != "rows"}, indent=2))


if __name__ == "__main__":
    main()