import argparse
import csv
import json
import math
import os
import statistics
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import label
from torch import Tensor
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .data import (
    YCBCR_VALID_LUT,
    Record,
    SegmentationDataset,
    decode_rle,
    encode_rle,
    read_records,
    split_records,
)
from .ema import ModelEMA
from .models import build_model
from .models.base import SegmentationModel

ADN_FORENSIC_MODELS = {
    "adn_dinov2_s": "adn_small",
    "adn_dinov3_s": "adn_dinov3_small",
    "adn_dinov3_splus": "adn_dinov3_small_plus",
    "adn_dinov3_b": "adn_dinov3_base",
}

THRESHOLDS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def segmentation_loss(logits: Tensor, target: Tensor, valid: Tensor) -> Tensor:
    logits, target, valid = logits.float(), target.float(), valid.float()
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    dims = (1, 2, 3)
    bce = (bce * valid).sum(dims) / valid.sum(dims).clamp_min(1)
    probability = logits.sigmoid() * valid
    target = target * valid
    intersection = (probability * target).sum(dims)
    dice = (2 * intersection + 1) / (probability.sum(dims) + target.sum(dims) + 1)
    return (bce + 1 - dice).mean()


def binary_metrics(tp: int, predicted: int, truth: int) -> tuple[float, float]:
    if predicted == 0 and truth == 0:
        return 1.0, 1.0
    if predicted == 0 or truth == 0:
        return 0.0, 0.0
    return tp / (predicted + truth - tp), tp / truth


def autocast_context(device: torch.device, amp: str) -> torch.autocast:
    return torch.autocast(
        device_type=device.type, dtype=torch.bfloat16 if amp == "bf16" else torch.float16,
        enabled=amp != "off",
    )


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def make_loader(dataset: SegmentationDataset, args: argparse.Namespace, training: bool) -> DataLoader:
    generator = torch.Generator().manual_seed(args.seed + dataset.epoch)
    return DataLoader(
        dataset, batch_size=args.batch_size if training else 1, shuffle=training,
        num_workers=args.workers, pin_memory=args.device == "cuda", generator=generator,
    )


def forward_model(model: SegmentationModel, batch: dict[str, Tensor], device: torch.device) -> Tensor:
    images = batch["image"].to(device, non_blocking=True)
    if getattr(model, "accepts_forensic", False) and "forensic" in batch:
        return model(images, batch["forensic"].to(device, non_blocking=True))
    return model(images)


def training_step(
    model: SegmentationModel, batch: dict[str, Tensor], optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler, device: torch.device, amp: str,
) -> float:
    optimizer.zero_grad(set_to_none=True)
    with autocast_context(device, amp):
        logits = forward_model(model, batch, device)
        loss = segmentation_loss(
            logits, batch["target"].to(device, non_blocking=True),
            batch["valid"].to(device, non_blocking=True),
        )
    if not torch.isfinite(loss).item():
        raise FloatingPointError(f"Non-finite training loss: {loss.item()}")
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        max_norm=1.0, error_if_nonfinite=True,
    )
    scaler.step(optimizer)
    scaler.update()
    return loss.item()


def original_probabilities(
    logits: Tensor, resized_hw: Tensor, record: Record, *, fill_holes: bool = True,
) -> Tensor:
    if not torch.isfinite(logits).all().item():
        raise FloatingPointError(f"Non-finite prediction for {record.image_id}.")
    h, w = map(int, resized_hw)
    prob = F.interpolate(
        logits[:, :, :h, :w].float(), size=(record.height, record.width),
        mode="bilinear", align_corners=False,
    ).sigmoid()[0, 0]
    if fill_holes and record.path.is_file():
        with Image.open(record.path) as source:
            arr = np.asarray(source.convert("RGB"), dtype=np.uint8)
        inv = ~YCBCR_VALID_LUT[arr[..., 0], arr[..., 1], arr[..., 2]]
        unc = (arr > 0).all(axis=-1) & (arr < 255).all(axis=-1)
        fg = prob.detach().cpu().numpy() >= 0.35
        lbl, n_lbl = label(~fg)
        if n_lbl > 0:
            border = set(
                np.unique(np.concatenate((lbl[0, :], lbl[-1, :], lbl[:, 0], lbl[:, -1])))
            )
            counts = np.bincount(lbl.ravel())
            fill = np.zeros(n_lbl + 1, dtype=np.bool_)
            for c in range(1, n_lbl + 1):
                if c in border:
                    continue
                hm = lbl == c
                if counts[c] <= 500 or inv[hm].mean() >= 0.003 or unc[hm].mean() < 0.5:
                    fill[c] = True
            if fill.any():
                hole_mask = torch.from_numpy(fill[lbl]).to(prob.device)
                prob = torch.where(hole_mask, prob.clamp_min(0.95), prob)
    return prob


@torch.no_grad()
def evaluate(
    model: SegmentationModel, dataset: SegmentationDataset, args: argparse.Namespace,
    device: torch.device, limit: int | None = None,
) -> list[dict[str, float]]:
    model.eval()
    totals = np.zeros((len(THRESHOLDS), 2), dtype=np.float64)
    count = 0
    for batch in make_loader(dataset, args, False):
        record = dataset.records[int(batch["index"][0])]
        with autocast_context(device, args.amp):
            logits = forward_model(model, batch, device)
        probability = original_probabilities(logits, batch["resized_hw"][0], record).flatten()
        truth = torch.from_numpy(
            decode_rle(record.annotation, record.height, record.width).copy()
        ).to(device).flatten().bool()
        truth_count = int(truth.sum())
        for i, threshold in enumerate(THRESHOLDS):
            tp = predicted_count = 0
            for offset in range(0, truth.numel(), 1_000_000):
                prediction = probability[offset:offset + 1_000_000] >= threshold
                predicted_count += int(prediction.sum())
                tp += int((prediction & truth[offset:offset + 1_000_000]).sum())
            totals[i] += binary_metrics(tp, predicted_count, truth_count)
        count += 1
        if count % 100 == 0:
            print(f"Validation: {count}/{len(dataset)}", flush=True)
        if limit is not None and count >= limit:
            break
    if not count:
        raise ValueError("Validation contains no images.")
    result = []
    for threshold, (miou, recall) in zip(THRESHOLDS, totals / count):
        row = {"threshold": threshold, "miou": float(miou), "mrecall": float(recall)}
        if args.recall_weight is not None:
            row["score"] = float((1 - args.recall_weight) * miou + args.recall_weight * recall)
        result.append(row)
    return result


def model_config(args: argparse.Namespace) -> dict:
    if args.model.startswith("unet_"):
        return {
            "architecture": "unet", "encoder": args.model.removeprefix("unet_"),
            "image_size": args.image_size,
        }
    if args.model == "adn_dinov2":
        return {
            "architecture": "adn", "image_size": args.image_size,
            "rank": args.rank, "gradient_checkpointing": not args.no_checkpointing,
        }
    if args.model in ADN_FORENSIC_MODELS:
        config = {
            "architecture": ADN_FORENSIC_MODELS[args.model],
            "image_size": args.image_size,
            "rank": args.rank, "gradient_checkpointing": not args.no_checkpointing,
        }
        if args.lora_alpha is not None:
            config["lora_alpha"] = args.lora_alpha
        if args.lora_ffn:
            config["lora_ffn"] = True
        return config
    return {
        "architecture": "sam", "model_type": args.model,
        "image_size": args.image_size, "rank": args.rank,
        "prompt_tokens": args.prompt_tokens, "gradient_checkpointing": not args.no_checkpointing,
    }


def save_checkpoint(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def train(
    model: SegmentationModel, train_set: SegmentationDataset, val_set: SegmentationDataset | None,
    args: argparse.Namespace, device: torch.device,
) -> None:
    output = args.output
    if not args.resume and output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty; use --resume or a new --output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=args.lr, weight_decay=0.01,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and args.amp == "fp16")
    ema = None if args.no_ema else ModelEMA(model, args.ema_decay)
    train_ids = [record.image_id for record in train_set.records]
    val_ids = [record.image_id for record in val_set.records] if val_set is not None else []
    run_config = {
        **model_config(args), "seed": args.seed, "validation_fraction": args.val_fraction,
        "batch_size": args.batch_size, "lr": args.lr, "amp": args.amp,
        "recall_weight": args.recall_weight, "train_ids": train_ids, "validation_ids": val_ids,
        "sam_checkpoint": str(args.checkpoint.resolve()) if args.checkpoint else None,
        "augmentation": args.augmentation, "ema_decay": args.ema_decay, "no_ema": args.no_ema,
    }
    best_score, start_epoch = -math.inf, 0
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu", weights_only=True)
        if saved["run_config"] != run_config:
            raise ValueError("Resume configuration or dataset split differs from the saved run.")
        model.load_trainable_state(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        if ema is not None:
            ema.load_state_dict(saved["ema"])
        torch.set_rng_state(saved["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
        best_score, start_epoch = saved["best_score"], saved["epoch"]
    if start_epoch >= args.epochs:
        raise ValueError("--epochs must exceed the number of already completed epochs.")
    with (output / "split.json").open("w", encoding="utf-8") as stream:
        json.dump({"seed": args.seed, "train": train_ids, "validation": val_ids}, stream, indent=2)
    with (output / "config.json").open("w", encoding="utf-8") as stream:
        json.dump({**run_config, "epochs": args.epochs}, stream, indent=2)
    selection_metric = "score" if args.recall_weight is not None else "miou"
    if val_set is None:
        print("Training on all labeled images with no validation. Saving last.pt with threshold 0.5.", flush=True)
    else:
        print(f"Checkpoint/threshold selection: {selection_metric}; validation uses original image sizes.", flush=True)
    for epoch in range(start_epoch, args.epochs):
        train_set.epoch = epoch
        model.train()
        synchronize(device)
        started = time.perf_counter()
        loss_sum = seen = 0
        loader = make_loader(train_set, args, True)
        for step, batch in enumerate(loader, 1):
            loss = training_step(model, batch, optimizer, scaler, device, args.amp)
            if ema is not None:
                ema.update(model)
            size = batch["image"].shape[0]
            loss_sum += loss * size
            seen += size
            if step == 1 or step % 50 == 0 or step == len(loader):
                elapsed = time.perf_counter() - started
                eta = elapsed / step * (len(loader) - step)
                print(
                    f"Epoch {epoch + 1}/{args.epochs} step {step}/{len(loader)} "
                    f"loss={loss:.4f} remaining={eta / 60:.1f} min", flush=True,
                )
        synchronize(device)
        train_seconds = time.perf_counter() - started
        metrics = []
        best = None
        improved = False
        threshold = 0.5
        validation_seconds = 0.0
        if val_set is not None:
            validation_started = time.perf_counter()
            with ema.apply(model) if ema is not None else nullcontext():
                metrics = evaluate(model, val_set, args, device)
            synchronize(device)
            validation_seconds = time.perf_counter() - validation_started
            best = max(metrics, key=lambda row: row[selection_metric])
            threshold = best["threshold"]
            improved = best[selection_metric] > best_score
            best_score = max(best_score, best[selection_metric])
        summary = {
            "epoch": epoch + 1, "train_loss": loss_sum / seen, "best_threshold": best,
            "threshold_metrics": metrics, "train_seconds": train_seconds,
            "validation_seconds": validation_seconds,
            "evaluation_weights": "ema" if ema is not None else "raw",
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        print(json.dumps(summary), flush=True)
        payload = {
            "epoch": epoch + 1, "model": model.trainable_state(), "config": model_config(args),
            "run_config": run_config, "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
            "best_score": best_score, "threshold": threshold,
            "sam_checkpoint": str(args.checkpoint.resolve()) if args.checkpoint else None,
            "ema": ema.state_dict() if ema is not None else None,
            "eval_ema": ema is not None, "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
        }
        save_checkpoint(output / "last.pt", payload)
        if improved:
            save_checkpoint(output / "best.pt", payload)
        with (output / "metrics.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(summary) + "\n")


def benchmark(
    model: SegmentationModel, train_set: SegmentationDataset, val_set: SegmentationDataset,
    args: argparse.Namespace, device: torch.device,
) -> None:
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad), lr=args.lr
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and args.amp == "fp16")
    ema = None if args.no_ema else ModelEMA(model, args.ema_decay)
    model.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    loader = make_loader(train_set, args, True)
    iterator = iter(loader)
    durations = []
    for step in range(args.warmup + args.steps):
        synchronize(device)
        started = time.perf_counter()
        try:
            batch = next(iterator)
        except StopIteration:
            raise ValueError("Benchmark requests more batches than the training split contains.") from None
        loss = training_step(model, batch, optimizer, scaler, device, args.amp)
        if ema is not None:
            ema.update(model)
        synchronize(device)
        seconds = time.perf_counter() - started
        if step >= args.warmup:
            durations.append(seconds)
        print(
            f"Benchmark {step + 1}/{args.warmup + args.steps}: {seconds:.3f}s loss={loss:.4f}",
            flush=True,
        )
    validation_started = time.perf_counter()
    with ema.apply(model) if ema is not None else nullcontext():
        evaluate(model, val_set, args, device, limit=args.val_steps)
    synchronize(device)
    validation_per_image = (time.perf_counter() - validation_started) / min(args.val_steps, len(val_set))
    batch_seconds = statistics.mean(durations)
    train_estimate = batch_seconds * math.ceil(len(train_set) / args.batch_size)
    validation_estimate = validation_per_image * len(val_set)
    report = {
        "config": model_config(args), "random_initialization": args.random_init,
        "batch_size": args.batch_size, "amp": args.amp, "workers": args.workers,
        "augmentation": args.augmentation, "ema": ema is not None,
        "train_images": len(train_set), "validation_images": len(val_set),
        "measured_train_batches": len(durations), "train_batch_seconds_mean": batch_seconds,
        "train_batch_seconds_median": statistics.median(durations),
        "validation_image_seconds": validation_per_image,
        "estimated_train_minutes_per_epoch": train_estimate / 60,
        "estimated_validation_minutes_per_epoch": validation_estimate / 60,
        "estimated_total_minutes_per_epoch": (train_estimate + validation_estimate) / 60,
        "peak_cuda_allocated_gib": torch.cuda.max_memory_allocated(device) / 1024**3
        if device.type == "cuda" else None,
        "note": "Short-run estimate; excludes checkpoint writes and long-run thermal changes. "
        "Random initialization measures execution only, not pretrained model quality.",
    }
    print(json.dumps(report, indent=2), flush=True)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")


@torch.no_grad()
def predict(args: argparse.Namespace, device: torch.device) -> None:
    if args.output_csv.exists():
        raise FileExistsError(f"Refusing to overwrite submission: {args.output_csv}")
    saved = torch.load(args.weights, map_location="cpu", weights_only=True)
    checkpoint_path = args.checkpoint
    if checkpoint_path is None and saved["sam_checkpoint"] is not None:
        checkpoint_path = Path(saved["sam_checkpoint"])
    model = build_model(
        checkpoint_path=checkpoint_path,
        pretrained=saved["config"].get("architecture") in ("adn", *ADN_FORENSIC_MODELS.values()),
        weights_dir=getattr(args, "pretrained_dir", Path("checkpoints") / "backbones"),
        **saved["config"],
    ).to(device).eval()
    model.load_trainable_state(saved["ema"]["shadow"] if saved["eval_ema"] else saved["model"])
    records = read_records(args.data, "test")
    dataset = SegmentationDataset(records, saved["config"]["image_size"], False, args.seed)
    threshold = saved["threshold"] if args.threshold is None else args.threshold
    rows = []
    for batch in make_loader(dataset, args, False):
        record = records[int(batch["index"][0])]
        with autocast_context(device, args.amp):
            logits = forward_model(model, batch, device)
        probability = original_probabilities(
            logits, batch["resized_hw"][0], record,
            fill_holes=not getattr(args, "no_hole_filling", False),
        )
        mask = (probability >= threshold).to(torch.uint8).cpu().numpy()
        encoded = encode_rle(mask, args.rle_order)
        if args.submission_format == "web":
            rows.append({"ID": record.image_id, "Predicted": encoded})
        else:
            rows.append({
                "ID": record.image_id, "annotation": encoded,
                "height": record.height, "width": record.width, "Usage": "Public",
            })
        if len(rows) % 50 == 0:
            print(f"Predicted {len(rows)}/{len(records)}", flush=True)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} masks to {args.output_csv}; RLE={args.rle_order}, threshold={threshold}.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="U-Net or promptless SAM + LoRA binary segmentation.")
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("train", "benchmark", "predict"):
        sub = commands.add_parser(command)
        sub.add_argument("--data", type=Path, default=Path("dataset"))
        sub.add_argument("--checkpoint", type=Path)
        sub.add_argument("--pretrained-dir", type=Path, default=Path("checkpoints") / "backbones")
        sub.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
        sub.add_argument("--amp", choices=("bf16", "fp16", "off"), default="bf16")
        sub.add_argument("--workers", type=int, default=0)
        sub.add_argument("--seed", type=int, default=4487)
        sub.add_argument("--batch-size", type=int)
        if command == "predict":
            sub.add_argument("--weights", type=Path, required=True)
            sub.add_argument("--output-csv", type=Path, required=True)
            sub.add_argument("--rle-order", choices=("column", "row"), required=True)
            sub.add_argument("--submission-format", choices=("web", "template"), required=True)
            sub.add_argument("--threshold", type=float)
            sub.add_argument(
                "--no-hole-filling", action="store_true",
                help="Skip enclosed-region filling before applying the mask threshold.",
            )
        else:
            sub.add_argument(
                "--model",
                choices=(
                    "unet_resnet18", "unet_resnet34", "adn_dinov2", *ADN_FORENSIC_MODELS,
                    "vit_b", "vit_l", "vit_h",
                ),
                default="unet_resnet18",
            )
            sub.add_argument("--image-size", type=int, default=None)
            sub.add_argument("--rank", type=int, default=8)
            sub.add_argument(
                "--lora-alpha", type=float, help="ADN LoRA alpha for the forensic-fusion models (default: 16).",
            )
            sub.add_argument(
                "--lora-ffn", action="store_true",
                help="Also adapt all SwiGLU projections in DINOv3 S+.",
            )
            sub.add_argument("--prompt-tokens", type=int, default=8)
            sub.add_argument("--no-checkpointing", action="store_true")
            sub.add_argument(
                "--val-fraction", type=float, default=0.1,
                help="Fraction of labeled data held out for validation. For train, 0 uses all images.",
            )
            sub.add_argument("--lr", type=float)
            sub.add_argument("--augmentation", choices=("none", "geometry", "light"), default="light")
            sub.add_argument("--no-ema", action="store_true")
            sub.add_argument("--ema-decay", type=float, default=0.999)
            sub.add_argument(
                "--recall-weight", type=float,
                help="Only set after confirming the competition formula; otherwise select by mIoU.",
            )
            if command == "train":
                sub.add_argument("--epochs", type=int, default=3)
                sub.add_argument("--output", type=Path)
                sub.add_argument("--resume", type=Path)
            else:
                sub.add_argument("--random-init", action="store_true")
                sub.add_argument("--steps", type=int, default=10)
                sub.add_argument("--warmup", type=int, default=3)
                sub.add_argument("--val-steps", type=int, default=5)
                sub.add_argument("--report", type=Path)
    args = parser.parse_args()
    is_unet = args.command != "predict" and args.model.startswith("unet_")
    is_adn_forensic = args.command != "predict" and args.model in ADN_FORENSIC_MODELS
    is_adn = is_adn_forensic or (args.command != "predict" and args.model == "adn_dinov2")
    is_sam = args.command != "predict" and not (is_unet or is_adn)
    if args.command != "predict" and args.image_size is None:
        args.image_size = 448 if is_adn else 512
    if args.batch_size is None:
        use_small_batch = is_adn and args.model in ("adn_dinov2", "adn_dinov3_b")
        args.batch_size = 4 if use_small_batch else (8 if is_unet or is_adn_forensic else 1)
    if args.workers < 0 or args.batch_size < 1:
        parser.error("Workers must be nonnegative and batch size must be positive.")
    if args.command != "predict":
        if args.lr is None:
            args.lr = 3e-4 if (is_unet or is_adn) else 1e-4
        if args.lora_alpha is not None and (
            not is_adn_forensic or not math.isfinite(args.lora_alpha) or args.lora_alpha <= 0
        ):
            parser.error("--lora-alpha requires an ADN forensic-fusion model and a positive, finite value.")
        if args.lora_ffn and args.model != "adn_dinov3_splus":
            parser.error("--lora-ffn requires --model adn_dinov3_splus.")
        if args.command == "train" and args.output is None:
            suffix = f"{args.model}_s{args.image_size}_aug-{args.augmentation}"
            if is_adn:
                suffix += f"_r{args.rank}"
                if args.lora_alpha is not None:
                    suffix += f"_alpha{args.lora_alpha:g}"
                if args.lora_ffn:
                    suffix += "_ffn"
            elif is_sam:
                suffix += f"_r{args.rank}_p{args.prompt_tokens}"
            suffix += "_raw" if args.no_ema else "_ema"
            args.output = Path("runs") / suffix
        if not 0 < args.ema_decay < 1:
            parser.error("EMA decay must be in (0, 1).")
        if not math.isfinite(args.lr) or args.lr <= 0:
            parser.error("Learning rate must be positive and finite.")
        if not 0 <= args.val_fraction < 1 or (args.command == "benchmark" and args.val_fraction == 0):
            parser.error("Validation fraction must be in [0, 1) for train and (0, 1) for benchmark.")
        if args.val_fraction == 0 and args.recall_weight is not None:
            parser.error("--recall-weight requires a validation split.")
        if args.recall_weight is not None and not 0 <= args.recall_weight <= 1:
            parser.error("Recall weight must be in [0, 1].")
        if (is_unet or is_adn) and args.checkpoint is not None:
            parser.error("U-Net and ADN do not use a SAM --checkpoint.")
        if args.command == "train" and (
            (is_sam and args.checkpoint is None) or args.epochs < 1
        ):
            parser.error("Training requires positive --epochs; SAM also requires --checkpoint.")
        if args.command == "benchmark":
            if is_sam and (args.checkpoint is None) == (not args.random_init):
                parser.error("Benchmark requires exactly one of --checkpoint or --random-init.")
            if args.steps < 1 or args.warmup < 0 or args.val_steps < 1:
                parser.error("Benchmark steps and validation steps must be positive; warmup nonnegative.")
    elif args.threshold is not None and not 0 < args.threshold < 1:
        parser.error("Threshold must be in (0, 1).")
    if args.device == "cpu" and args.amp != "off":
        parser.error("Use --amp off with --device cpu.")
    return args


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable in this interpreter.")
    if device.type == "cuda" and args.amp == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 is unavailable; explicitly select --amp fp16 or --amp off.")
    torch.manual_seed(args.seed)
    if args.command == "predict":
        predict(args, device)
        return
    records = read_records(args.data, "train")
    training, validation = (
        split_records(records, args.val_fraction, args.seed)
        if args.val_fraction else (records, [])
    )
    train_set = SegmentationDataset(
        training, args.image_size, True, args.seed, augmentation=args.augmentation
    )
    val_set = SegmentationDataset(validation, args.image_size, False, args.seed) if validation else None
    print(f"Training={len(training)}, validation={len(validation)}.", flush=True)
    if validation:
        print("Split is stratified by edited area; original-image group metadata is unavailable.", flush=True)
    if args.command == "benchmark" and args.random_init:
        print("RANDOM INITIALIZATION: execution timing only; NOT a trained baseline.", flush=True)
    model = build_model(
        checkpoint_path=args.checkpoint,
        pretrained=args.command == "train" or not args.random_init,
        weights_dir=args.pretrained_dir,
        **model_config(args),
    ).to(device)
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    print(f"Parameters: {total:,} total, {trainable:,} trainable.", flush=True)
    if args.command == "benchmark":
        assert val_set is not None
        benchmark(model, train_set, val_set, args, device)
    else:
        train(model, train_set, val_set, args, device)


if __name__ == "__main__":
    main()
