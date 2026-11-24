import argparse
import csv
import gc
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
from tqdm import tqdm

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

THRESHOLDS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def segmentation_loss(logits: Tensor, target: Tensor, valid: Tensor) -> Tensor:
    logits, target, valid = logits.float(), target.float(), valid.float()
    bce = F.binary_cross_entropy_with_logits(logits, target * valid, reduction="none")
    dims = (1, 2, 3)
    bce = (bce * valid).sum(dims) / valid.sum(dims).clamp_min(1)
    probability = logits.sigmoid() * valid
    target = target * valid
    intersection = (probability * target).sum(dims)
    dice = (2.0 * intersection + 1.0) / (probability.sum(dims) + target.sum(dims) + 1.0)
    return (bce + 1.0 - dice).mean()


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


def apply_forensic_hole_closure(
    prob: Tensor, record: Record, fg_threshold: float = 0.35, edge_snap: float = 0.0,
) -> Tensor:
    if record.path.is_file():
        with Image.open(record.path) as source:
            arr = np.asarray(source.convert("RGB"), dtype=np.uint8)
        inv = ~YCBCR_VALID_LUT[arr[..., 0], arr[..., 1], arr[..., 2]]
        unc = (arr > 0).all(axis=-1) & (arr < 255).all(axis=-1)
        if edge_snap > 0.0:
            inv_t = torch.from_numpy(inv.astype(np.float32)).to(prob.device)
            band = (prob > 0.15) & (prob < 0.85)
            prob = torch.where(band, (prob + edge_snap * (inv_t - 0.35)).clamp(0.0, 1.0), prob)
        fg = prob.detach().cpu().numpy() >= fg_threshold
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
                if counts[c] <= 500 or inv[hm].mean() >= 0.0008 or unc[hm].mean() < 0.5:
                    fill[c] = True
            if fill.any():
                hole_mask = torch.from_numpy(fill[lbl]).to(prob.device)
                prob = torch.where(hole_mask, prob.clamp_min(0.95), prob)
    return prob


def original_probabilities(
    logits: Tensor, resized_hw: Tensor, record: Record, fg_threshold: float = 0.35,
) -> Tensor:
    if not torch.isfinite(logits).all().item():
        raise FloatingPointError(f"Non-finite prediction for {record.image_id}.")
    h, w = map(int, resized_hw)
    prob = F.interpolate(
        logits[:, :, :h, :w].float(), size=(record.height, record.width),
        mode="bilinear", align_corners=False,
    ).sigmoid()[0, 0]
    return apply_forensic_hole_closure(prob, record, fg_threshold)


@torch.no_grad()
def evaluate(
    model: SegmentationModel, dataset: SegmentationDataset, args: argparse.Namespace,
    device: torch.device, limit: int | None = None,
) -> list[dict[str, float]]:
    model.eval()
    totals = np.zeros((len(THRESHOLDS), 2), dtype=np.float64)
    count = 0
    total_val = min(limit, len(dataset)) if limit is not None else len(dataset)
    val_bar = tqdm(make_loader(dataset, args, False), total=total_val, desc="[val]", ncols=100, leave=False)
    for batch in val_bar:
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
        cur_best_miou = float((totals[:, 0] / count).max())
        val_bar.set_postfix(mIoU=f"{cur_best_miou:.4f}", refresh=False)
        if limit is not None and count >= limit:
            break
    val_bar.close()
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
    if args.model == "adn_dinov2_s":
        return {
            "architecture": "adn_small", "image_size": args.image_size,
            "rank": args.rank, "gradient_checkpointing": not args.no_checkpointing,
        }
    if args.model in ("adn_pro_s", "adn_pro_b", "adn_clean_b", "adn_clean_l"):
        return {
            "architecture": args.model, "image_size": args.image_size,
            "rank": args.rank, "gradient_checkpointing": not args.no_checkpointing,
        }
    if args.model in ("convnext_b", "convnext_t"):
        return {
            "architecture": args.model, "image_size": args.image_size,
            "gradient_checkpointing": not args.no_checkpointing,
        }
    return {
        "architecture": "sam", "model_type": args.model,
        "image_size": args.image_size, "rank": args.rank,
        "prompt_tokens": args.prompt_tokens, "gradient_checkpointing": not args.no_checkpointing,
    }


def _cpu_compact_optimizer_state(optimizer: torch.optim.Optimizer) -> dict:
    raw = optimizer.state_dict()
    compact_state = {}
    for k, st in raw["state"].items():
        compact_state[k] = {
            sk: (
                sv.detach().to(device="cpu", dtype=torch.bfloat16)
                if isinstance(sv, Tensor) and sv.dtype == torch.float32 and sk in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq")
                else (sv.detach().cpu().clone() if isinstance(sv, Tensor) else sv)
            )
            for sk, sv in st.items()
        }
    return {"state": compact_state, "param_groups": raw["param_groups"]}


def save_checkpoint(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(".tmp")
    gc.collect()
    with temporary.open("wb") as stream:
        torch.save(payload, stream, _use_new_zipfile_serialization=False)
        stream.flush()
    last_err: PermissionError | None = None
    for attempt in range(20):
        try:
            os.replace(temporary, path)
            return
        except PermissionError as err:
            last_err = err
            time.sleep(0.5 * (attempt + 1))
    if last_err is not None:
        raise last_err


def train(
    model: SegmentationModel, train_set: SegmentationDataset, val_set: SegmentationDataset | None,
    args: argparse.Namespace, device: torch.device,
) -> None:
    output = args.output
    if not args.resume and output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty; use --resume or a new --output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    if hasattr(model, "encoder") and args.model.startswith("convnext_"):
        backbone_params = [p for p in model.encoder.parameters() if p.requires_grad]
        encoder_ids = {id(p) for p in backbone_params}
        head_params = [p for p in model.parameters() if p.requires_grad and id(p) not in encoder_ids]
        param_groups = [
            {"params": backbone_params, "lr": args.lr * 0.25},
            {"params": head_params, "lr": args.lr},
        ]
    else:
        param_groups = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr, weight_decay=0.01)
    use_cosine = bool(getattr(args, "cosine_lr", False))
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.05)
        if use_cosine else None
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and args.amp == "fp16")
    ema = None if args.no_ema else ModelEMA(model, args.ema_decay)
    train_ids = [record.image_id for record in train_set.records]
    val_ids = [] if val_set is None else [record.image_id for record in val_set.records]
    run_config = {
        **model_config(args), "seed": args.seed, "validation_fraction": args.val_fraction,
        "batch_size": args.batch_size, "lr": args.lr, "amp": args.amp,
        "recall_weight": args.recall_weight, "train_ids": train_ids, "validation_ids": val_ids,
        "sam_checkpoint": str(args.checkpoint.resolve()) if args.checkpoint else None,
        "augmentation": args.augmentation, "ema_decay": args.ema_decay, "no_ema": args.no_ema,
    }
    best_score, start_epoch = -math.inf, 0
    init_weights = getattr(args, "init_weights", None)
    if init_weights:
        init_saved = torch.load(init_weights, map_location="cpu", weights_only=True)
        init_state = (
            init_saved["ema"]["shadow"]
            if init_saved.get("eval_ema") and init_saved.get("ema") is not None
            else init_saved["model"]
        )
        model.load_trainable_state(init_state)
        if ema is not None:
            ema = ModelEMA(model, args.ema_decay)
            if init_saved.get("ema") is not None and "updates" in init_saved["ema"]:
                ema.updates = int(init_saved["ema"]["updates"])
        print(f"Loaded warm-start weights from {init_weights} for resolution {args.image_size}.", flush=True)
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu", weights_only=True)
        if saved["run_config"] != run_config:
            raise ValueError("Resume configuration or dataset split differs from the saved run.")
        model.load_trainable_state(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        for st in optimizer.state.values():
            for sk, sv in list(st.items()):
                if isinstance(sv, Tensor) and sv.dtype == torch.bfloat16:
                    st[sk] = sv.float()
        scaler.load_state_dict(saved["scaler"])
        if scheduler is not None and saved.get("scheduler") is not None:
            scheduler.load_state_dict(saved["scheduler"])
        if ema is not None:
            ema.load_state_dict(saved["ema"])
        torch.set_rng_state(saved["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
        best_score, start_epoch = saved["best_score"], saved["epoch"]
        del saved
        gc.collect()
    if start_epoch >= args.epochs:
        raise ValueError("--epochs must exceed the number of already completed epochs.")
    with (output / "split.json").open("w", encoding="utf-8") as stream:
        json.dump({"seed": args.seed, "train": train_ids, "validation": val_ids}, stream, indent=2)
    with (output / "config.json").open("w", encoding="utf-8") as stream:
        json.dump({**run_config, "epochs": args.epochs}, stream, indent=2)
    selection_metric = "score" if args.recall_weight is not None else "miou"
    if val_set is not None:
        print(f"Checkpoint/threshold selection: {selection_metric}; validation uses original image sizes.", flush=True)
    else:
        print("Full-5000 training mode (no validation holdout); saving latest EMA checkpoint to best.pt each epoch.", flush=True)
    for epoch in range(start_epoch, args.epochs):
        train_set.epoch = epoch
        model.train()
        synchronize(device)
        started = time.perf_counter()
        loss_sum = seen = 0
        loader = make_loader(train_set, args, True)
        cur_lr = optimizer.param_groups[-1]["lr"]
        step_bar = tqdm(loader, desc=f"Epoch {epoch + 1}/{args.epochs} (lr={cur_lr:.2e})", ncols=110)
        for step, batch in enumerate(step_bar, 1):
            loss = training_step(model, batch, optimizer, scaler, device, args.amp)
            if ema is not None:
                ema.update(model)
            size = batch["image"].shape[0]
            loss_sum += loss * size
            seen += size
            step_bar.set_postfix(loss=f"{loss:.4f}", avg=f"{loss_sum / seen:.4f}", refresh=False)
        step_bar.close()
        del loader, step_bar
        gc.collect()
        if scheduler is not None:
            scheduler.step()
        synchronize(device)
        train_seconds = time.perf_counter() - started
        if val_set is not None:
            validation_started = time.perf_counter()
            with ema.apply(model) if ema is not None else nullcontext():
                metrics = evaluate(model, val_set, args, device)
            synchronize(device)
            validation_seconds = time.perf_counter() - validation_started
            best = max(metrics, key=lambda row: row[selection_metric])
            improved = best[selection_metric] > best_score
            best_score = max(best_score, best[selection_metric])
            best_thr = best["threshold"]
        else:
            metrics = []
            validation_seconds = 0.0
            best = {"threshold": 0.42, "miou": None, "mrecall": None}
            improved = True
            best_score = -(loss_sum / seen)
            best_thr = 0.42
        summary = {
            "epoch": epoch + 1, "train_loss": loss_sum / seen, "best_threshold": best,
            "threshold_metrics": metrics, "train_seconds": train_seconds,
            "validation_seconds": validation_seconds,
            "evaluation_weights": "ema" if ema is not None else "raw",
            "learning_rate": cur_lr,
        }
        print(json.dumps(summary), flush=True)
        model_cpu = model.trainable_state()
        ema_cpu = ema.state_dict() if ema is not None else None
        payload = {
            "epoch": epoch + 1,
            "model": {k: v.bfloat16() if v.dtype == torch.float32 else v for k, v in model_cpu.items()},
            "config": model_config(args),
            "run_config": run_config,
            "optimizer": _cpu_compact_optimizer_state(optimizer),
            "scaler": scaler.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "best_score": best_score, "threshold": best_thr,
            "sam_checkpoint": str(args.checkpoint.resolve()) if args.checkpoint else None,
            "ema": (
                {
                    "decay": ema_cpu["decay"],
                    "updates": ema_cpu["updates"],
                    "shadow": {k: v.bfloat16() if v.dtype == torch.float32 else v for k, v in ema_cpu["shadow"].items()},
                }
                if ema_cpu is not None else None
            ),
            "eval_ema": ema is not None, "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
        }
        del model_cpu, ema_cpu
        save_checkpoint(output / "last.pt", payload)
        if improved:
            best_payload = {
                "epoch": payload["epoch"],
                "model": payload["model"],
                "config": payload["config"],
                "best_score": payload["best_score"],
                "threshold": payload["threshold"],
                "sam_checkpoint": payload["sam_checkpoint"],
                "ema": payload["ema"],
                "eval_ema": payload["eval_ema"],
            }
            save_checkpoint(output / "best.pt", best_payload)
            del best_payload
        del payload
        gc.collect()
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
def _raw_scale_logit(
    model: SegmentationModel, batch: dict[str, Tensor], record: Record,
    device: torch.device, amp: str, flip_tta: bool,
) -> Tensor:
    h, w = map(int, batch["resized_hw"][0])
    with autocast_context(device, amp):
        logits = forward_model(model, batch, device)
    if not torch.isfinite(logits).all().item():
        raise FloatingPointError(f"Non-finite prediction for {record.image_id}.")
    lg = logits[:, :, :h, :w].float()
    if flip_tta:
        flipped_batch = dict(batch)
        img_f = batch["image"].clone()
        img_f[:, :, :h, :w] = img_f[:, :, :h, :w].flip(-1)
        flipped_batch["image"] = img_f
        if "forensic" in batch:
            for_f = batch["forensic"].clone()
            for_f[:, :, :h, :w] = for_f[:, :, :h, :w].flip(-1)
            flipped_batch["forensic"] = for_f
        with autocast_context(device, amp):
            logits_f = forward_model(model, flipped_batch, device)
        lg = 0.5 * (lg + logits_f[:, :, :h, :w].float().flip(-1))
    return F.interpolate(
        lg, size=(record.height, record.width), mode="bicubic", align_corners=False
    )[0, 0]


@torch.no_grad()
def _raw_scale_probability(
    model: SegmentationModel, batch: dict[str, Tensor], record: Record,
    device: torch.device, amp: str, flip_tta: bool,
) -> Tensor:
    h, w = map(int, batch["resized_hw"][0])
    with autocast_context(device, amp):
        logits = forward_model(model, batch, device)
    if not torch.isfinite(logits).all().item():
        raise FloatingPointError(f"Non-finite prediction for {record.image_id}.")
    prob = F.interpolate(
        logits[:, :, :h, :w].float(), size=(record.height, record.width),
        mode="bilinear", align_corners=False,
    ).sigmoid()[0, 0]
    if flip_tta:
        flipped_batch = dict(batch)
        img_f = batch["image"].clone()
        img_f[:, :, :h, :w] = img_f[:, :, :h, :w].flip(-1)
        flipped_batch["image"] = img_f
        if "forensic" in batch:
            for_f = batch["forensic"].clone()
            for_f[:, :, :h, :w] = for_f[:, :, :h, :w].flip(-1)
            flipped_batch["forensic"] = for_f
        with autocast_context(device, amp):
            logits_f = forward_model(model, flipped_batch, device)
        prob_f = F.interpolate(
            logits_f[:, :, :h, :w].float(), size=(record.height, record.width),
            mode="bilinear", align_corners=False,
        ).sigmoid()[0, 0].flip(-1)
        prob = 0.5 * (prob + prob_f)
    return prob


@torch.no_grad()
def predict(args: argparse.Namespace, device: torch.device) -> None:
    if args.output_csv.exists():
        raise FileExistsError(f"Refusing to overwrite submission: {args.output_csv}")
    weight_paths = [args.weights] + list(getattr(args, "extra_weights", None) or [])
    model_weights_arg = getattr(args, "model_weights", None)
    if model_weights_arg is not None:
        if len(model_weights_arg) != len(weight_paths):
            raise ValueError("--model-weights count must match total models (1 + len(--extra-weights)).")
        m_weights = [float(w) for w in model_weights_arg]
    else:
        m_weights = [1.0] * len(weight_paths)
    edge_snap = float(getattr(args, "edge_snap", 0.0) or 0.0)

    records = read_records(args.data, "test")
    override_size = getattr(args, "image_size", None)
    tta_scales_arg = getattr(args, "tta_scales", None)
    flip_tta = bool(getattr(args, "tta_flip", False))

    models: list[SegmentationModel] = []
    model_Configs: list[dict] = []
    default_size = None
    default_threshold = 0.42
    for idx, w_path in enumerate(weight_paths):
        saved = torch.load(w_path, map_location="cpu", weights_only=True)
        checkpoint_path = args.checkpoint
        if checkpoint_path is None and saved["sam_checkpoint"] is not None:
            checkpoint_path = Path(saved["sam_checkpoint"])
        if idx == 0:
            default_size = override_size if override_size is not None else saved["config"]["image_size"]
            default_threshold = saved["threshold"]
        base_s = int(tta_scales_arg[0]) if tta_scales_arg else int(default_size)
        arch = saved["config"].get("architecture", "")
        div = 32 if arch.startswith("convnext_") else (14 if arch.startswith("adn") else 16)
        init_size = max(div, round(base_s / div) * div)
        config = {**saved["config"], "image_size": init_size}
        m = build_model(
            checkpoint_path=checkpoint_path,
            pretrained=arch in ("adn", "adn_small", "adn_pro_s", "adn_pro_b", "adn_clean_b", "adn_clean_l"),
            **config,
        ).to(device).eval()
        m.load_trainable_state(saved["ema"]["shadow"] if saved["eval_ema"] else saved["model"])
        models.append(m)
        model_Configs.append(config)

    scales = [int(s) for s in tta_scales_arg] if tta_scales_arg else [int(default_size)]
    threshold = default_threshold if args.threshold is None else args.threshold
    rows = []
    if len(scales) == 1 and not flip_tta and len(models) == 1 and edge_snap == 0.0:
        s0 = models[0].image_size
        dataset = SegmentationDataset(records, s0, False, args.seed)
        pred_bar = tqdm(make_loader(dataset, args, False), total=len(records), desc=f"[predict s={s0}]", ncols=100)
        for batch in pred_bar:
            record = records[int(batch["index"][0])]
            with autocast_context(device, args.amp):
                logits = forward_model(models[0], batch, device)
            probability = original_probabilities(logits, batch["resized_hw"][0], record, threshold)
            mask = (probability >= threshold).to(torch.uint8).cpu().numpy()
            encoded = encode_rle(mask, args.rle_order)
            if args.submission_format == "web":
                rows.append({"ID": record.image_id, "Predicted": encoded})
            else:
                rows.append({
                    "ID": record.image_id, "annotation": encoded,
                    "height": record.height, "width": record.width, "Usage": "Public",
                })
        pred_bar.close()
    else:
        needed_sizes: list[int] = []
        model_scale_pairs: list[tuple[SegmentationModel, int, float]] = []
        for m, cfg, mw in zip(models, model_Configs, m_weights):
            arch = cfg.get("architecture", "")
            div = 32 if arch.startswith("convnext_") else (14 if arch.startswith("adn") else 16)
            for s in scales:
                eff_s = max(div, round(s / div) * div)
                if eff_s not in needed_sizes:
                    needed_sizes.append(eff_s)
                model_scale_pairs.append((m, eff_s, mw))
        iters_map = {
            s: iter(make_loader(SegmentationDataset(records, s, False, args.seed), args, False))
            for s in needed_sizes
        }
        scale_str = "+".join(map(str, scales)) + ("+flip" if flip_tta else "")
        if len(models) > 1:
            scale_str += f"x{len(models)}m"
        pred_bar = tqdm(range(len(records)), total=len(records), desc=f"[predict {scale_str}]", ncols=105)
        for _ in pred_bar:
            batches_map = {s: next(it) for s, it in iters_map.items()}
            first_batch = batches_map[needed_sizes[0]]
            record = records[int(first_batch["index"][0])]
            prob_sum = None
            w_total = 0.0
            for m, eff_s, mw in model_scale_pairs:
                m.image_size = eff_s
                p = _raw_scale_probability(m, batches_map[eff_s], record, device, args.amp, flip_tta)
                prob_sum = (p * mw) if prob_sum is None else (prob_sum + p * mw)
                w_total += mw
            raw_prob = prob_sum / w_total
            probability = apply_forensic_hole_closure(raw_prob, record, threshold, edge_snap=edge_snap)
            mask = (probability >= threshold).to(torch.uint8).cpu().numpy()
            encoded = encode_rle(mask, args.rle_order)
            if args.submission_format == "web":
                rows.append({"ID": record.image_id, "Predicted": encoded})
            else:
                rows.append({
                    "ID": record.image_id, "annotation": encoded,
                    "height": record.height, "width": record.width, "Usage": "Public",
                })
        pred_bar.close()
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
            sub.add_argument("--extra-weights", type=Path, nargs="+", default=None, help="Additional checkpoints for logit ensembling.")
            sub.add_argument("--model-weights", type=float, nargs="+", default=None, help="Per-model ensemble weights (e.g. 0.65 0.35).")
            sub.add_argument("--edge-snap", type=float, default=0.0, help="Native-pixel YCbCr boundary snapping strength (e.g. 0.15).")
            sub.add_argument("--output-csv", type=Path, required=True)
            sub.add_argument("--rle-order", choices=("column", "row"), required=True)
            sub.add_argument("--submission-format", choices=("web", "template"), required=True)
            sub.add_argument("--threshold", type=float)
            sub.add_argument("--image-size", type=int, default=None, help="Override inference resolution (e.g. 672 or 784).")
            sub.add_argument("--tta-scales", type=int, nargs="+", default=None, help="Multi-scale inference resolutions (e.g. 672 784 896).")
            sub.add_argument("--tta-flip", action="store_true", help="Enable horizontal flip TTA.")
        else:
            sub.add_argument(
                "--model",
                choices=(
                    "unet_resnet18", "unet_resnet34", "adn_dinov2", "adn_dinov2_s",
                    "adn_pro_s", "adn_pro_b", "adn_clean_b", "adn_clean_l",
                    "convnext_b", "convnext_t", "vit_b", "vit_l", "vit_h",
                ),
                default="unet_resnet18",
            )
            sub.add_argument("--image-size", type=int, default=None)
            sub.add_argument("--rank", type=int, default=8)
            sub.add_argument("--prompt-tokens", type=int, default=8)
            sub.add_argument("--no-checkpointing", action="store_true")
            sub.add_argument("--val-fraction", type=float, default=0.1, help="Validation fraction; set to 0 for full 5000 training.")
            sub.add_argument("--fold", type=int, default=0, help="Stratified K-Fold index (0-based).")
            sub.add_argument("--lr", type=float)
            sub.add_argument("--augmentation", choices=("none", "geometry", "light", "strong"), default="light")
            sub.add_argument("--no-ema", action="store_true")
            sub.add_argument("--ema-decay", type=float, default=0.999)
            sub.add_argument("--cosine-lr", action="store_true", help="Enable CosineAnnealingLR schedule.")
            sub.add_argument(
                "--recall-weight", type=float,
                help="Only set after confirming the competition formula; otherwise select by mIoU.",
            )
            if command == "train":
                sub.add_argument("--epochs", type=int, default=3)
                sub.add_argument("--output", type=Path)
                sub.add_argument("--resume", type=Path)
                sub.add_argument("--init-weights", type=Path, help="Warm-start from an existing checkpoint (e.g. 448->672/784 fine-tuning).")
            else:
                sub.add_argument("--random-init", action="store_true")
                sub.add_argument("--steps", type=int, default=10)
                sub.add_argument("--warmup", type=int, default=3)
                sub.add_argument("--val-steps", type=int, default=5)
                sub.add_argument("--report", type=Path)
    args = parser.parse_args()
    is_unet = args.command != "predict" and args.model.startswith("unet_")
    is_convnext = args.command != "predict" and args.model in ("convnext_b", "convnext_t")
    is_adn_small = args.command != "predict" and args.model in ("adn_dinov2_s", "adn_pro_s")
    is_adn = args.command != "predict" and args.model in (
        "adn_dinov2", "adn_dinov2_s", "adn_pro_s", "adn_pro_b", "adn_clean_b", "adn_clean_l"
    )
    is_sam = args.command != "predict" and not (is_unet or is_adn or is_convnext)
    if args.command != "predict" and args.image_size is None:
        args.image_size = 448 if is_adn else 512
    if args.batch_size is None:
        args.batch_size = 8 if (is_unet or is_adn_small) else (4 if (is_adn or is_convnext) else 1)
    if args.workers < 0 or args.batch_size < 1:
        parser.error("Workers must be nonnegative and batch size must be positive.")
    if args.command != "predict":
        if args.lr is None:
            args.lr = 3e-4 if (is_unet or is_adn) else (1.5e-4 if is_convnext else 1e-4)
        if args.command == "train" and args.output is None:
            suffix = f"{args.model}_s{args.image_size}_aug-{args.augmentation}"
            if is_adn:
                suffix += f"_r{args.rank}"
            elif is_sam:
                suffix += f"_r{args.rank}_p{args.prompt_tokens}"
            if args.val_fraction == 0:
                suffix += "_full5k"
            elif getattr(args, "fold", 0) != 0:
                suffix += f"_f{args.fold}"
            suffix += "_raw" if args.no_ema else "_ema"
            args.output = Path("runs") / suffix
        if not 0 < args.ema_decay < 1:
            parser.error("EMA decay must be in (0, 1).")
        valid_val = (0 <= args.val_fraction < 1) if args.command == "train" else (0 < args.val_fraction < 1)
        if not math.isfinite(args.lr) or args.lr <= 0 or not valid_val:
            parser.error("Learning rate must be positive; validation fraction must be in [0, 1) for train or (0, 1) for benchmark.")
        if args.recall_weight is not None and not 0 <= args.recall_weight <= 1:
            parser.error("Recall weight must be in [0, 1].")
        if (is_unet or is_adn or is_convnext) and args.checkpoint is not None:
            parser.error("U-Net, ConvNeXt-V2, and ADN-DINOv2 do not use a SAM --checkpoint.")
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
    if args.val_fraction == 0:
        training, validation = records, []
        val_set = None
    else:
        training, validation = split_records(
            records, args.val_fraction, args.seed, fold=getattr(args, "fold", 0)
        )
        val_set = SegmentationDataset(validation, args.image_size, False, args.seed)
    train_set = SegmentationDataset(
        training, args.image_size, True, args.seed, augmentation=args.augmentation
    )
    print(
        f"Training={len(train_set)}, validation={0 if val_set is None else len(val_set)}. "
        "Split is stratified by edited area; original-image group metadata is unavailable.",
        flush=True,
    )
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
        benchmark(model, train_set, val_set, args, device)
    else:
        train(model, train_set, val_set, args, device)


if __name__ == "__main__":
    main()
