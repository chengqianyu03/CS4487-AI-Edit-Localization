"""Unified Champion v2 Pipeline: 4-Regime Stage-1 Ensemble + Stage-2 Native Residual Refiner.

Eliminates the 74.3M DetectiveSAM bottleneck and 4 intermediate MLP/CNN stages, fixes the
0.0000 JPEG failure and Grok JPEG-composite domain shift, and optimizes directly for high
pixel-level mIoU + mRecall across Clean WebP, Grok-Composite, and JPEG test images.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import io
import json
import math
import os
import random
import time
from contextlib import nullcontext
from pathlib import Path

os.environ.setdefault("XFORMERS_DISABLED", "1")

import numpy as np
import torch
from numpy.typing import NDArray
from PIL import Image, ImageEnhance
from scipy import ndimage
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

import localization  # noqa: F401 - ensures XFORMERS_DISABLED & hashlib.file_digest polyfill
from localization.data import PIXEL_MEAN, YCBCR_VALID_LUT, Record, decode_rle, encode_rle, read_records, split_records
from localization.ema import ModelEMA
from localization.forensics import (
    FORENSIC_CHANNELS,
    YCBCR_UNION_LUT,
    apply_smart_hole_closure,
    extract_calibrated_forensics,
    make_eval_regime_rgb,
    native_gamut_stats,
    simulate_training_regime,
)
from localization.models.adn import SRMFilter
from localization.models.base import SegmentationModel
from localization.models.champion import (
    NATIVE_EXPERT_CHANNELS,
    ChampionConvNeXtV2,
    ChampionDinoReg,
    RobustParentResidualExpert,
)
from localization.training import binary_metrics, save_checkpoint

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
SHARED_SPLIT = RUNS / "adn_dinov2_s_s784_aug-light_r8_ema" / "split.json"

STAGE2_SIDE = 128
STAGE2_MARGIN = 24
STAGE2_PATCHES = 12
STAGE2_RADIUS = 24
STAGE2_TILE = 256
STAGE2_HALO = 64


# ---------------------------------------------------------------------------
# Splits & Test Records
# ---------------------------------------------------------------------------


def load_fold_records(data_root: Path, fold: int = 0, seed: int = 4487) -> tuple[list[Record], list[Record]]:
    records = read_records(data_root, "train")
    by_id = {r.image_id: r for r in records}
    if fold == 0 and SHARED_SPLIT.is_file():
        sp = json.loads(SHARED_SPLIT.read_text(encoding="utf-8"))
        train_recs = [by_id[i] for i in sp["train"]]
        val_recs = [by_id[i] for i in sp["validation"]]
        return train_recs, val_recs
    return split_records(records, 0.1, seed, fold=fold)


def discover_test_records(data_root: Path, images_dir: Path | None = None) -> list[Record]:
    if images_dir is None:
        return read_records(data_root, "test")
    exts = {".webp", ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    files = sorted(p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in exts)
    if not files:
        raise FileNotFoundError(f"No supported image files found in {images_dir}")
    seen: set[str] = set()
    out: list[Record] = []
    for p in files:
        stem = p.stem
        if stem in seen:
            raise ValueError(f"Duplicate image stem in {images_dir}: {stem}")
        seen.add(stem)
        with Image.open(p) as im:
            w, h = im.size
        out.append(Record(stem, "", h, w, p, 0.0))
    return out


# ---------------------------------------------------------------------------
# Stage-1 Dataset, Loss, Model Builder, Training & Multi-Scale Inference
# ---------------------------------------------------------------------------


class ChampionStage1Dataset(Dataset[dict[str, Tensor]]):
    def __init__(self, records: list[Record], image_size: int, augment: bool, seed: int = 4487) -> None:
        self.base_records = records
        self.image_size = image_size
        self.augment = augment
        self.seed = seed
        self.epoch = 0
        if augment:
            # Oversample small-area edits (<1.5% image area) so tiny objects get strong gradients
            small = [r for r in records if 0.0 < r.fraction < 0.015]
            self.records = list(records) + small
        else:
            self.records = list(records)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        record = self.records[index]
        seed_i = self.seed + self.epoch * 100_003 + index
        rng = random.Random(seed_i)
        rng_np = np.random.default_rng(seed_i)

        scale = self.image_size / max(record.height, record.width)
        h = max(1, round(record.height * scale))
        w = max(1, round(record.width * scale))

        with Image.open(record.path) as source:
            if source.size != (record.width, record.height):
                raise ValueError(f"Dimension mismatch for {record.image_id}")
            rgb_native = np.asarray(source.convert("RGB"), dtype=np.uint8)

        mask_u8 = decode_rle(record.annotation, record.height, record.width)
        if self.augment:
            rgb_aug, force_drop = simulate_training_regime(rgb_native, mask_u8.astype(bool), rng_np)
        else:
            rgb_aug, force_drop = rgb_native, False

        forensic_hw = extract_calibrated_forensics(rgb_aug, (w, h), force_drop_gamut=force_drop)
        rgb_pil = Image.fromarray(rgb_aug).resize((w, h), Image.Resampling.BILINEAR)
        if self.augment and rng.random() < 0.35:
            for enhancer in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
                rgb_pil = enhancer(rgb_pil).enhance(rng.uniform(0.90, 1.10))

        pixels = torch.from_numpy(np.asarray(rgb_pil, dtype=np.float32)).permute(2, 0, 1) / 255.0
        image = torch.tensor(PIXEL_MEAN, dtype=torch.float32).reshape(3, 1, 1).div(255.0)
        image = image.expand(3, self.image_size, self.image_size).clone()
        image[:, :h, :w] = pixels

        forensic = torch.zeros((FORENSIC_CHANNELS, self.image_size, self.image_size), dtype=torch.float32)
        forensic[:, :h, :w] = forensic_hw

        target = torch.zeros((1, self.image_size, self.image_size), dtype=torch.float32)
        valid = torch.zeros_like(target)
        valid[:, :h, :w] = 1.0
        mask_resized = Image.fromarray(mask_u8 * 255).resize((w, h), Image.Resampling.BOX)
        target[:, :h, :w] = torch.from_numpy(np.asarray(mask_resized, dtype=np.float32)) / 255.0

        if self.augment:
            if rng.random() < 0.5:
                image[:, :, :w] = image[:, :, :w].flip(-1)
                forensic[:, :, :w] = forensic[:, :, :w].flip(-1)
                target[:, :, :w] = target[:, :, :w].flip(-1)
            if rng.random() < 0.25:
                image[:, :h, :] = image[:, :h, :].flip(-2)
                forensic[:, :h, :] = forensic[:, :h, :].flip(-2)
                target[:, :h, :] = target[:, :h, :].flip(-2)

        return {
            "image": image,
            "forensic": forensic,
            "target": target,
            "valid": valid,
            "index": torch.tensor(index),
            "resized_hw": torch.tensor((h, w)),
        }


def champion_stage1_loss(logits: Tensor, target: Tensor, valid: Tensor) -> Tensor:
    logits, target, valid = logits.float(), target.float(), valid.float()
    # Boundary-weighted BCE (3x extra weight within 5px of target transition)
    high = F.max_pool2d(target, 5, 1, 2)
    low = -F.max_pool2d(-target, 5, 1, 2)
    edge = (high - low).clamp(0.0, 1.0)
    w_pix = (1.0 + 3.0 * edge) * valid
    bce_raw = F.binary_cross_entropy_with_logits(logits, target * valid, reduction="none")
    dims = (1, 2, 3)
    bce = (bce_raw * w_pix).sum(dims) / w_pix.sum(dims).clamp_min(1.0)

    prob = logits.sigmoid() * valid
    tgt = target * valid
    tp = (prob * tgt).sum(dims)
    fp = (prob * (1.0 - tgt)).sum(dims)
    fn = ((1.0 - prob) * tgt).sum(dims)

    soft_iou = 1.0 - (tp + 1.0) / (tp + fp + fn + 1.0)
    # Recall-aware Tversky (penalizes FN slightly more than FP to align with IoU + Recall metric)
    tversky = 1.0 - (tp + 1.0) / (tp + 0.42 * fp + 0.58 * fn + 1.0)
    return (bce + 0.5 * soft_iou + 0.5 * tversky).mean()


def build_stage1_model(arch: str, image_size: int, rank: int = 16, pretrained: bool = True, grad_ckpt: bool = True) -> SegmentationModel:
    if arch == "dino_l_reg":
        return ChampionDinoReg(image_size=image_size, backbone="dinov2_vitl14_reg", rank=rank, pretrained=pretrained, gradient_checkpointing=grad_ckpt)
    if arch == "dino_b_reg":
        return ChampionDinoReg(image_size=image_size, backbone="dinov2_vitb14_reg", rank=rank, pretrained=pretrained, gradient_checkpointing=grad_ckpt)
    if arch == "convnext_b":
        return ChampionConvNeXtV2(image_size=image_size, variant="base", pretrained=pretrained, gradient_checkpointing=grad_ckpt)
    if arch == "convnext_t":
        return ChampionConvNeXtV2(image_size=image_size, variant="tiny", pretrained=pretrained, gradient_checkpointing=grad_ckpt)
    raise ValueError(f"Unknown Stage-1 architecture: {arch}")


def arch_divisor(arch: str) -> int:
    return 32 if arch.startswith("convnext_") else 14


PRESET_STAGE1: dict[str, list[str]] = {
    # 2nd-Place Leaderboard Model (Best overall: heterogeneous 2-Fold DINOv2-L-Reg4 + ConvNeXt-V2-Base @ 896)
    "2nd-with-convnext": [
        str(RUNS / "champ_v2_dinoL_s784_f0" / "best.pt") + ":672,784:0.34,0.46",
        str(RUNS / "champ_v2_dinoL_s784_f1" / "best.pt") + ":672,784:0.34,0.46",
        str(RUNS / "champ_v2_cnxB_s896_f0" / "best.pt") + ":768,960:0.32,0.08",
    ],
    # 3rd-Place Leaderboard Model (Compact 96 MB self-trained weights: 2-Fold DINOv2-L-Reg4 without ConvNeXt-V2)
    "3rd-no-convnext": [
        str(RUNS / "champ_v2_dinoL_s784_f0" / "best.pt") + ":672,784:0.50",
        str(RUNS / "champ_v2_dinoL_s784_f1" / "best.pt") + ":672,784:0.50",
    ],
}
DEFAULT_STAGE2_DIR = RUNS / "champ_v2_stage2_experts"


def _load_torch_payload(path: Path) -> dict:
    if path.is_file():
        return torch.load(path, map_location="cpu", weights_only=True)
    parts = sorted(path.parent.glob(path.name + ".part*"))
    if not parts:
        raise FileNotFoundError(f"Checkpoint not found (neither {path} nor {path}.part*): {path}")
    raw_bytes = b"".join(p.read_bytes() for p in parts)
    meta_path = path.parent / (path.name + ".sha256.json")
    if meta_path.is_file():
        expected = json.loads(meta_path.read_text(encoding="utf-8"))["sha256"]
        actual = hashlib.sha256(raw_bytes).hexdigest()
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch reassembling {path}: expected {expected}, got {actual}")
    return torch.load(io.BytesIO(raw_bytes), map_location="cpu", weights_only=True)


def load_stage1_checkpoint(path: Path, device: torch.device) -> tuple[SegmentationModel, dict]:
    saved = _load_torch_payload(path)
    cfg = saved["config"]
    need_pretrained = not cfg["arch"].startswith("convnext_")
    model = build_stage1_model(
        cfg["arch"], cfg["image_size"], rank=cfg.get("rank", 16), pretrained=need_pretrained, grad_ckpt=False
    ).to(device).eval()
    state = saved["ema"]["shadow"] if saved.get("eval_ema") and saved.get("ema") else saved["model"]
    model.load_trainable_state(state)
    return model, cfg


@torch.inference_mode()
def predict_stage1_native_prob(
    models_and_scales: list[tuple[SegmentationModel, list[int], float, float]],
    rgb_native: NDArray[np.uint8],
    device: torch.device,
    *,
    flip_tta: bool = True,
    fg_threshold: float = 0.42,
    edge_snap: float = 0.12,
) -> Tensor:
    """Single-decode multi-model multi-scale Stage-1 probability prediction at native resolution."""
    orig_h, orig_w = rgb_native.shape[:2]
    needed_sizes = sorted({s for _, scales, _, _ in models_and_scales for s in scales})
    _, _, _, hg_img, _ = native_gamut_stats(rgb_native)

    # Pre-build resized image + calibrated 6-ch forensic once per unique scale!
    scale_tensors: dict[int, tuple[Tensor, Tensor, int, int]] = {}
    rgb_pil = Image.fromarray(rgb_native)
    mean_t = torch.tensor(PIXEL_MEAN, dtype=torch.float32, device=device).reshape(1, 3, 1, 1).div(255.0)

    for s in needed_sizes:
        sc = s / max(orig_h, orig_w)
        h, w = max(1, round(orig_h * sc)), max(1, round(orig_w * sc))
        f_hw = extract_calibrated_forensics(rgb_native, (w, h)).to(device, non_blocking=True)
        im_r = np.asarray(rgb_pil.resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32)
        pix = torch.from_numpy(im_r).to(device, non_blocking=True).permute(2, 0, 1).div(255.0)

        img_pad = mean_t.expand(1, 3, s, s).clone()
        img_pad[0, :, :h, :w] = pix
        for_pad = torch.zeros((1, FORENSIC_CHANNELS, s, s), dtype=torch.float32, device=device)
        for_pad[0, :, :h, :w] = f_hw
        scale_tensors[s] = (img_pad, for_pad, h, w)

    logit_sum: Tensor | None = None
    weight_sum = 0.0

    for model, scales, w_gamut, w_nogamut in models_and_scales:
        m_weight = w_gamut if hg_img else w_nogamut
        if m_weight <= 0.0:
            continue
        for s in scales:
            img_pad, for_pad, h, w = scale_tensors[s]
            model.image_size = s
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                if flip_tta:
                    img_f = img_pad.clone()
                    img_f[:, :, :h, :w] = img_f[:, :, :h, :w].flip(-1)
                    for_f = for_pad.clone()
                    for_f[:, :, :h, :w] = for_f[:, :, :h, :w].flip(-1)
                    b_img = torch.cat((img_pad, img_f), dim=0)
                    b_for = torch.cat((for_pad, for_f), dim=0)
                    out = model(b_img, b_for).float()
                    lg_crop = 0.5 * (out[0:1, :, :h, :w] + out[1:2, :, :h, :w].flip(-1))
                else:
                    lg_crop = model(img_pad, for_pad)[:, :, :h, :w].float()

            lg_native = F.interpolate(lg_crop, size=(orig_h, orig_w), mode="bicubic", align_corners=False)[0, 0]
            logit_sum = (lg_native * m_weight) if logit_sum is None else (logit_sum + lg_native * m_weight)
            weight_sum += m_weight

    assert logit_sum is not None and weight_sum > 0
    mean_logit = logit_sum / weight_sum
    prob = mean_logit.sigmoid()
    return apply_smart_hole_closure(prob, rgb_native, fg_threshold=fg_threshold, edge_snap=edge_snap)


def evaluate_stage1_regimes(
    models_and_scales: list[tuple[SegmentationModel, list[int], float]],
    val_records: list[Record],
    device: torch.device,
    regimes: tuple[str, ...] = ("clean", "grok_resized", "grok_same", "jpeg90"),
    thresholds: tuple[float, ...] = (0.35, 0.40, 0.44, 0.50),
) -> dict[str, dict]:
    summary: dict[str, dict] = {}
    for regime in regimes:
        totals = np.zeros((len(thresholds), 2), dtype=np.float64)
        pbar = tqdm(val_records, desc=f"[val {regime}]", ncols=100, leave=False)
        for idx, r in enumerate(pbar):
            with Image.open(r.path) as im:
                rgb_orig = np.asarray(im.convert("RGB"), dtype=np.uint8)
            truth = decode_rle(r.annotation, r.height, r.width).astype(bool)
            rgb = make_eval_regime_rgb(rgb_orig, truth, 448700 + idx, regime)
            prob = predict_stage1_native_prob(models_and_scales, rgb, device, flip_tta=True)
            p_np = prob.cpu().numpy()
            t_sum = int(truth.sum())
            for ti, thr in enumerate(thresholds):
                pred = p_np >= thr
                totals[ti] += binary_metrics(int((pred & truth).sum()), int(pred.sum()), t_sum)
        means = totals / len(val_records)
        rows_thr = []
        for thr, (miou, mrec) in zip(thresholds, means):
            rows_thr.append(
                {
                    "threshold": thr,
                    "miou": float(miou),
                    "mrecall": float(mrec),
                    "score_w30": float(0.70 * miou + 0.30 * mrec),
                    "score_w50": float(0.50 * miou + 0.50 * mrec),
                }
            )
        best = max(rows_thr, key=lambda x: x["score_w30"])
        summary[regime] = {"best_w30": best, "thresholds": rows_thr}
        print(
            f"  [{regime:12s}] thr={best['threshold']:.2f} | mIoU={best['miou']:.5f} | "
            f"mRecall={best['mrecall']:.5f} | w30={best['score_w30']:.5f} | w50={best['score_w50']:.5f}",
            flush=True,
        )
    return summary


def train_stage1(args: argparse.Namespace) -> None:
    device = torch.device("cuda")
    output: Path = args.output
    output.mkdir(parents=True, exist_ok=True)
    train_recs, val_recs = load_fold_records(args.data, fold=args.fold, seed=args.seed)
    if args.smoke:
        train_recs, val_recs = train_recs[:24], val_recs[:10]

    div = arch_divisor(args.arch)
    if args.image_size % div:
        raise ValueError(f"--image-size {args.image_size} must be divisible by {div} for {args.arch}")

    model = build_stage1_model(
        args.arch, args.image_size, rank=args.rank, pretrained=True, grad_ckpt=not args.no_checkpointing
    ).to(device)

    if hasattr(model, "encoder") and args.arch.startswith("convnext_"):
        enc_params = [p for p in model.encoder.parameters() if p.requires_grad]
        enc_ids = {id(p) for p in enc_params}
        head_params = [p for p in model.parameters() if p.requires_grad and id(p) not in enc_ids]
        param_groups = [{"params": enc_params, "lr": args.lr * 0.25}, {"params": head_params, "lr": args.lr}]
    else:
        param_groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": args.lr}]

    optimizer = torch.optim.AdamW(param_groups, lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.05)
    ema = ModelEMA(model, args.ema_decay)

    cfg = {"arch": args.arch, "image_size": args.image_size, "rank": args.rank, "fold": args.fold, "seed": args.seed}
    start_epoch = 0
    best_metric = -math.inf

    if args.init_weights is not None:
        init_saved = torch.load(args.init_weights, map_location="cpu", weights_only=True)
        init_state = init_saved["ema"]["shadow"] if init_saved.get("eval_ema") and init_saved.get("ema") else init_saved["model"]
        model.load_trainable_state(init_state)
        ema = ModelEMA(model, args.ema_decay)
        if init_saved.get("ema") and "updates" in init_saved["ema"]:
            ema.updates = int(init_saved["ema"]["updates"])
        print(f"Loaded warm-start weights from {args.init_weights} for {args.arch} @ {args.image_size}", flush=True)

    resume_path = output / "last.pt"
    if args.resume and resume_path.is_file():
        saved = torch.load(resume_path, map_location="cpu", weights_only=True)
        model.load_trainable_state(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        ema.load_state_dict(saved["ema"])
        start_epoch = int(saved["epoch"])
        best_metric = float(saved["best_metric"])
        print(f"Resumed {output} from epoch {start_epoch} (best_metric={best_metric:.5f})", flush=True)

    (output / "split.json").write_text(
        json.dumps({"fold": args.fold, "seed": args.seed, "train": [r.image_id for r in train_recs], "validation": [r.image_id for r in val_recs]}, indent=2),
        encoding="utf-8",
    )
    (output / "config.json").write_text(json.dumps({**cfg, "epochs": args.epochs, "lr": args.lr, "batch_size": args.batch_size}, indent=2), encoding="utf-8")

    train_set = ChampionStage1Dataset(train_recs, args.image_size, augment=True, seed=args.seed)
    # Stratified 125-image fast validation slice every epoch + full 500 on final epoch
    val_sorted = sorted(val_recs, key=lambda r: (r.fraction, r.image_id))
    val_fast = val_recs if args.smoke else val_sorted[::4]

    accum = max(1, args.accum)
    for epoch in range(start_epoch, args.epochs):
        train_set.epoch = epoch
        model.train()
        gen = torch.Generator().manual_seed(args.seed + epoch)
        loader = DataLoader(
            train_set,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.workers,
            pin_memory=True,
            persistent_workers=args.workers > 0 and epoch == start_epoch and False,
            generator=gen,
        )
        t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        seen = 0
        pbar = tqdm(loader, desc=f"[{args.arch} s={args.image_size} ep {epoch+1}/{args.epochs}]", ncols=110)
        total_batches = len(loader)
        for step, batch in enumerate(pbar, 1):
            imgs = batch["image"].to(device, non_blocking=True)
            fors = batch["forensic"].to(device, non_blocking=True)
            tgts = batch["target"].to(device, non_blocking=True)
            vals = batch["valid"].to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(imgs, fors)
                loss = champion_stage1_loss(logits, tgts, vals)
            if not torch.isfinite(loss).item():
                raise FloatingPointError(f"Non-finite Stage-1 loss at ep {epoch+1} step {step}: {loss.item()}")
            window = min(accum, total_batches - ((step - 1) // accum) * accum)
            (loss / window).backward()
            if step % accum == 0 or step == total_batches:
                nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.5, error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                ema.update(model)
            bsz = imgs.shape[0]
            loss_sum += float(loss.detach()) * bsz
            seen += bsz
            pbar.set_postfix(loss=f"{loss_sum / seen:.4f}", refresh=False)
        scheduler.step()
        train_sec = time.perf_counter() - t0

        # Evaluate EMA across Clean + GrokResized + JPEG90
        is_last = (epoch + 1 == args.epochs)
        eval_subset = val_recs if (is_last and not args.smoke) else val_fast
        with ema.apply(model):
            model.eval()
            regimes_to_check = ("clean", "grok_resized", "grok_same", "jpeg90") if is_last else ("clean", "grok_resized", "jpeg90")
            val_summary = evaluate_stage1_regimes(
                [(model, [args.image_size], 1.0, 1.0)], eval_subset, device, regimes=regimes_to_check, thresholds=(0.38, 0.42, 0.50)
            )

        # Combined multi-regime selection score (prioritizes Clean + Grok while enforcing strong JPEG!)
        c_s = val_summary["clean"]["best_w30"]["score_w30"]
        g_s = val_summary["grok_resized"]["best_w30"]["score_w30"]
        j_s = val_summary["jpeg90"]["best_w30"]["score_w30"]
        composite = 0.50 * c_s + 0.35 * g_s + 0.15 * j_s
        improved = composite >= best_metric or is_last
        if composite > best_metric:
            best_metric = composite

        ema_state = ema.state_dict()
        model_cpu = {k: v.bfloat16() if v.dtype == torch.float32 else v for k, v in model.trainable_state().items()}
        ema_cpu = {
            "decay": ema_state["decay"],
            "updates": ema_state["updates"],
            "shadow": {k: v.bfloat16() if v.dtype == torch.float32 else v for k, v in ema_state["shadow"].items()},
        }
        save_checkpoint(
            output / "last.pt",
            {
                "epoch": epoch + 1,
                "config": cfg,
                "model": model_cpu,
                "ema": ema_cpu,
                "eval_ema": True,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best_metric": best_metric,
            },
        )
        if composite >= best_metric:
            save_checkpoint(
                output / "best.pt",
                {"epoch": epoch + 1, "config": cfg, "model": model_cpu, "ema": ema_cpu, "eval_ema": True, "best_metric": best_metric},
            )
        save_checkpoint(
            output / "final_ema.pt",
            {"epoch": epoch + 1, "config": cfg, "model": model_cpu, "ema": ema_cpu, "eval_ema": True, "best_metric": composite},
        )
        log_row = {
            "epoch": epoch + 1,
            "train_loss": loss_sum / seen,
            "train_sec": round(train_sec, 1),
            "composite": round(composite, 6),
            "clean_miou": round(val_summary["clean"]["best_w30"]["miou"], 6),
            "grok_miou": round(val_summary["grok_resized"]["best_w30"]["miou"], 6),
            "jpeg90_miou": round(val_summary["jpeg90"]["best_w30"]["miou"], 6),
        }
        with (output / "metrics.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(log_row) + "\n")
        print(f"Epoch {epoch+1} summary: {json.dumps(log_row)}", flush=True)
        gc.collect()


# ---------------------------------------------------------------------------
# Stage-2 Native Residual Features, Caching, 4-Regime Crop Training & Export
# ---------------------------------------------------------------------------


_SRM_FIXED: SRMFilter | None = None


def _get_srm(device: torch.device) -> SRMFilter:
    global _SRM_FIXED
    if _SRM_FIXED is None or next(_SRM_FIXED.buffers()).device != device:
        _SRM_FIXED = SRMFilter().to(device).eval()
    return _SRM_FIXED


def build_stage2_features(
    rgb_u8: Tensor,
    parent_logit: Tensor,
    has_gamut: Tensor,
    bg_est: Tensor,
    lut: Tensor,
) -> Tensor:
    """Construct 18-channel native feature tensor for RobustParentResidualExpert."""
    if rgb_u8.dtype != torch.uint8 or rgb_u8.ndim != 4 or rgb_u8.shape[1] != 3:
        raise ValueError("Expected uint8 RGB tensor [B, 3, H, W]")
    b = rgb_u8.shape[0]
    g = has_gamut.view(b, 1, 1, 1).float()
    bg = bg_est.view(b, 1, 1, 1).float()

    red, green, blue = rgb_u8.unbind(1)
    index = (red.int() << 16) + (green.int() << 8) + blue.int()
    inv_raw = (~lut[index.long()]).unsqueeze(1).float()
    inv = (inv_raw - bg).clamp(0.0, 1.0)
    cmin = rgb_u8.amin(1, keepdim=True)
    cmax = rgb_u8.amax(1, keepdim=True)
    obs = ((cmin > 0) & (cmax < 255) & ((cmax.int() - cmin.int()) > 2)).float()

    color = rgb_u8.float() / 255.0

    def pooled(v: Tensor, sz: int) -> Tensor:
        return F.avg_pool2d(v, sz, 1, padding=sz // 2, count_include_pad=False)

    detail = color - pooled(color, 3)
    chroma = torch.cat((detail[:, :1] - detail[:, 1:2], detail[:, 2:3] - detail[:, 1:2]), dim=1)
    srm_hi = _get_srm(rgb_u8.device)(color)

    p5 = pooled(inv, 5)
    p17_boost = (pooled(inv, 17) / 0.12).clamp(0.0, 1.0)

    p_lg = parent_logit.unsqueeze(1).float()
    p_norm = (p_lg / 6.0).clamp(-1.0, 1.0)
    p_prob = 2.0 * p_lg.sigmoid() - 1.0

    feats = torch.cat(
        (
            2.0 * color - 1.0,                    # 0..2  (3)
            (32.0 * detail).clamp(-1.0, 1.0),     # 3..5  (3)
            (48.0 * chroma).clamp(-1.0, 1.0),     # 6..7  (2)
            srm_hi,                               # 8..10 (3)
            g * (2.0 * inv - 1.0),                # 11    (1)
            g * (2.0 * p5 - 1.0),                 # 12    (1)
            g * (2.0 * obs - 1.0),                # 13    (1)
            2.0 * g.expand_as(p_norm) - 1.0,      # 14    (1) has_gamut
            p_norm,                               # 15    (1) parent_norm
            p_prob,                               # 16    (1) parent_prob
            g * (2.0 * p17_boost - 1.0),          # 17    (1) boosted Grok gamut
        ),
        dim=1,
    )
    return feats.contiguous(memory_format=torch.channels_last)


def editable_band_indices(mask: NDArray[np.bool_], radius: int = STAGE2_RADIUS) -> NDArray[np.int64]:
    sz = 2 * radius + 1
    return np.flatnonzero(
        ndimage.maximum_filter(mask, size=sz, mode="nearest")
        != ndimage.minimum_filter(mask, size=sz, mode="nearest")
    )


def sample_native_patches(
    rgb: NDArray[np.uint8],
    truth: NDArray[np.uint8],
    parent_logits: NDArray[np.float32],
    rng: np.random.Generator,
) -> tuple[NDArray[np.uint8], NDArray[np.float16], NDArray[np.uint8]]:
    """Sample STAGE2_PATCHES 128x128 native crops centered on GT/parent contours & hard errors."""
    h, w = truth.shape
    gt_edge = np.flatnonzero(
        ndimage.maximum_filter(truth, size=3, mode="nearest") != ndimage.minimum_filter(truth, size=3, mode="nearest")
    )
    pred_mask = parent_logits >= 0.0
    disagree = np.flatnonzero(pred_mask != truth.astype(bool))
    colors = rgb.reshape(-1, 3)[gt_edge] if len(gt_edge) else np.empty((0, 3), dtype=np.uint8)
    hard_edge = (
        gt_edge[(colors.min(1) <= 5) | (colors.max(1) >= 250) | (np.ptp(colors, axis=1) <= 10)]
        if len(gt_edge)
        else gt_edge
    )
    pos = np.flatnonzero(truth)
    uni = rng.integers(truth.size, size=STAGE2_PATCHES)

    def pick(pts: NDArray[np.int64], k: int) -> NDArray[np.int64]:
        return rng.choice(pts if len(pts) else uni, k, replace=True)

    centers = np.concatenate(
        (
            pick(gt_edge, 6),
            pick(disagree if len(disagree) else gt_edge, 3),
            pick(hard_edge if len(hard_edge) else gt_edge, 2),
            pick(pos, 1),
        )
    )
    band_full = np.zeros((h, w), dtype=np.uint8)
    band_full.ravel()[editable_band_indices(pred_mask, STAGE2_RADIUS)] = 1

    out_rgb_t = np.empty((STAGE2_PATCHES, 4, STAGE2_SIDE, STAGE2_SIDE), dtype=np.uint8)
    out_plg = np.empty((STAGE2_PATCHES, STAGE2_SIDE, STAGE2_SIDE), dtype=np.float16)
    out_bnd = np.empty((STAGE2_PATCHES, STAGE2_SIDE, STAGE2_SIDE), dtype=np.uint8)

    for idx, (r0, c0) in enumerate(zip(*np.unravel_index(centers, (h, w)))):
        top = int(r0 - STAGE2_SIDE // 2 + rng.integers(-20, 21))
        left = int(c0 - STAGE2_SIDE // 2 + rng.integers(-20, 21))
        rr = np.arange(top, top + STAGE2_SIDE).clip(0, h - 1)
        cc = np.arange(left, left + STAGE2_SIDE).clip(0, w - 1)
        ix = np.ix_(rr, cc)
        out_rgb_t[idx, :3] = rgb[ix].transpose(2, 0, 1)
        valid_rc = ((top + np.arange(STAGE2_SIDE) >= 0) & (top + np.arange(STAGE2_SIDE) < h))[:, None] & (
            (left + np.arange(STAGE2_SIDE) >= 0) & (left + np.arange(STAGE2_SIDE) < w)
        )
        out_rgb_t[idx, 3] = np.where(valid_rc, truth[ix], 255)
        out_plg[idx] = np.clip(parent_logits[ix], -12.0, 12.0).astype(np.float16)
        out_bnd[idx] = band_full[ix]
    return out_rgb_t, out_plg, out_bnd


class Stage2CropDataset(Dataset[tuple[Tensor, Tensor, Tensor, Tensor, Tensor]]):
    """Streams cached 128x128 crops with on-the-fly 4-regime JPEG/Grok simulation & parent perturbation."""

    def __init__(self, cache_dir: Path, indices: NDArray[np.int64], seed: int) -> None:
        self.cache_dir = cache_dir
        self.indices = indices
        self.seed = seed
        self.epoch = 0
        self._data: NDArray[np.uint8] | None = None
        self._plg: NDArray[np.float16] | None = None
        self._bnd: NDArray[np.uint8] | None = None

    def _ensure_open(self) -> None:
        if self._data is None:
            self._data = np.load(self.cache_dir / "native_uint8.npy", mmap_mode="r")
            self._plg = np.load(self.cache_dir / "parent_logits.npy", mmap_mode="r")
            self._bnd = np.load(self.cache_dir / "parent_band.npy", mmap_mode="r")

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        self._ensure_open()
        assert self._data is not None and self._plg is not None and self._bnd is not None
        raw_idx = int(self.indices[item])
        rng = np.random.default_rng(self.seed + self.epoch * 200_003 + item)

        pack = np.array(self._data[raw_idx], copy=True)  # [4, 128, 128]
        plg = np.array(self._plg[raw_idx], dtype=np.float32, copy=True)
        bnd = np.array(self._bnd[raw_idx], dtype=np.uint8, copy=True)

        rgb_hwc = pack[:3].transpose(1, 2, 0)
        tgt = pack[3]
        fg_mask = tgt == 1

        # On-the-fly 4-regime simulation on the 128x128 crop!
        rgb_aug, force_drop = simulate_training_regime(rgb_hwc, fg_mask, rng)
        if force_drop:
            has_gamut = 0.0
            bg_est = 0.0
        else:
            _, _, _, hg, bg_e = native_gamut_stats(rgb_aug)
            has_gamut = 1.0 if hg else 0.0
            bg_est = float(bg_e)

        # Mild realistic parent-logit perturbation to bridge train-in-sample vs unseen-test gap
        if rng.random() < 0.35:
            if rng.random() < 0.5:
                plg = ndimage.gaussian_filter(plg, sigma=float(rng.uniform(0.6, 1.6)))
            plg = plg + float(rng.normal(0.0, 0.35))
            # Update editable band consistently when parent shifts
            bnd = (
                ndimage.maximum_filter(plg >= 0.0, size=2 * STAGE2_RADIUS + 1, mode="nearest")
                != ndimage.minimum_filter(plg >= 0.0, size=2 * STAGE2_RADIUS + 1, mode="nearest")
            ).astype(np.uint8)

        k = int(rng.integers(4))
        flip = bool(rng.integers(2))
        rgb_chw = np.ascontiguousarray(rgb_aug.transpose(2, 0, 1))
        rgb_t = torch.from_numpy(rgb_chw)
        tgt_t = torch.from_numpy(tgt)
        plg_t = torch.from_numpy(plg)
        bnd_t = torch.from_numpy(bnd)

        if k:
            rgb_t = rgb_t.rot90(k, (-2, -1))
            tgt_t = tgt_t.rot90(k, (-2, -1))
            plg_t = plg_t.rot90(k, (-2, -1))
            bnd_t = bnd_t.rot90(k, (-2, -1))
        if flip:
            rgb_t = rgb_t.flip(-1)
            tgt_t = tgt_t.flip(-1)
            plg_t = plg_t.flip(-1)
            bnd_t = bnd_t.flip(-1)

        meta = torch.tensor([has_gamut, bg_est], dtype=torch.float32)
        return rgb_t, tgt_t, plg_t, bnd_t, meta


def stage2_loss(output: Tensor, parent: Tensor, band: Tensor, target: Tensor) -> Tensor:
    mask_logit = parent.unsqueeze(1).float() + band.unsqueeze(1).float() * output[:, :1].float()
    boundary_logit = output[:, 1:2].float()

    valid = target != 255
    truth = (target == 1).float().unsqueeze(1)
    known = valid.float().unsqueeze(1)

    def edge(sz: int) -> Tensor:
        high = F.max_pool2d(truth, sz, 1, sz // 2)
        low = -F.max_pool2d(-truth, sz, 1, sz // 2)
        return high - low

    core = (slice(None), slice(None), slice(STAGE2_MARGIN, -STAGE2_MARGIN), slice(STAGE2_MARGIN, -STAGE2_MARGIN))
    weights = ((1.0 + 3.0 * edge(5)) * known)[core]
    edge_truth = edge(3)[core]
    truth_c, known_c = truth[core], known[core]
    m_lg, b_lg = mask_logit[core], boundary_logit[core]

    bce = F.binary_cross_entropy_with_logits(m_lg, truth_c, reduction="none")
    per_crop = (weights * bce).sum((1, 2, 3)) / weights.sum((1, 2, 3)).clamp_min(1.0)

    prob = m_lg.sigmoid()
    tp = (prob * truth_c * known_c).sum((1, 2, 3))
    fp = (prob * (1.0 - truth_c) * known_c).sum((1, 2, 3))
    fn = ((1.0 - prob) * truth_c * known_c).sum((1, 2, 3))
    tversky = 1.0 - (tp + 1.0) / (tp + 0.44 * fp + 0.56 * fn + 1.0)
    with_fg = (truth_c * known_c).sum((1, 2, 3)) > 0

    edge_w = (1.0 + 4.0 * edge_truth) * known_c
    edge_bce = F.binary_cross_entropy_with_logits(b_lg, edge_truth, reduction="none")
    edge_l = (edge_bce * edge_w).sum((1, 2, 3)) / edge_w.sum((1, 2, 3)).clamp_min(1.0)
    return (per_crop + 0.30 * tversky * with_fg + 0.15 * edge_l).mean()


@torch.inference_mode()
def predict_stage2_delta(
    experts: list[RobustParentResidualExpert],
    rgb: NDArray[np.uint8],
    parent_logits: NDArray[np.float32],
    points: NDArray[np.int64],
    lut: Tensor,
    device: torch.device,
    *,
    dihedral_tta: bool = True,
) -> NDArray[np.float32]:
    result = np.empty(len(points), dtype=np.float32)
    if not len(points) or not experts:
        return result

    h, w = rgb.shape[:2]
    _, _, _, hg_bool, bg_e = native_gamut_stats(rgb)
    hg_val = 1.0 if hg_bool else 0.0

    rows, cols = np.unravel_index(points, (h, w))
    across = (w + STAGE2_TILE - 1) // STAGE2_TILE
    blocks = (rows // STAGE2_TILE) * across + cols // STAGE2_TILE
    order = np.argsort(blocks, kind="stable")

    for part in np.split(order, 1 + np.flatnonzero(np.diff(blocks[order]))):
        blk = int(blocks[part[0]])
        top, left = (blk // across) * STAGE2_TILE, (blk % across) * STAGE2_TILE
        core_h, core_w = min(STAGE2_TILE, h - top), min(STAGE2_TILE, w - left)
        full_h = 2 * STAGE2_HALO + 8 * ((core_h + 7) // 8)
        full_w = 2 * STAGE2_HALO + 8 * ((core_w + 7) // 8)

        rr = np.arange(top - STAGE2_HALO, top - STAGE2_HALO + full_h).clip(0, h - 1)
        cc = np.arange(left - STAGE2_HALO, left - STAGE2_HALO + full_w).clip(0, w - 1)
        ix = np.ix_(rr, cc)

        patch = torch.from_numpy(np.ascontiguousarray(rgb[ix].transpose(2, 0, 1))).unsqueeze(0).to(device)
        prior = torch.from_numpy(np.ascontiguousarray(parent_logits[ix])).unsqueeze(0).to(device)

        if dihedral_tta:
            # 4x dihedral views: id, hflip, vflip, hvflip
            b_pix = torch.cat((patch, patch.flip(-1), patch.flip(-2), patch.flip((-2, -1))), dim=0)
            b_pri = torch.cat((prior, prior.flip(-1), prior.flip(-2), prior.flip((-2, -1))), dim=0)
        else:
            b_pix = torch.cat((patch, patch.flip(-1)), dim=0)
            b_pri = torch.cat((prior, prior.flip(-1)), dim=0)

        n_views = b_pix.shape[0]
        hg_t = torch.full((n_views,), hg_val, dtype=torch.float32, device=device)
        bg_t = torch.full((n_views,), float(bg_e), dtype=torch.float32, device=device)
        feats = build_stage2_features(b_pix, b_pri, hg_t, bg_t, lut)

        total: Tensor | None = None
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            for model in experts:
                d = model(feats)[:, 0].float()
                if dihedral_tta:
                    unflipped = d[0] + d[1].flip(-1) + d[2].flip(-2) + d[3].flip((-2, -1))
                else:
                    unflipped = d[0] + d[1].flip(-1)
                total = unflipped if total is None else (total + unflipped)

        assert total is not None
        mean_d = (total / (n_views * len(experts)))[STAGE2_HALO : STAGE2_HALO + core_h, STAGE2_HALO : STAGE2_HALO + core_w]
        mean_np = mean_d.cpu().numpy()
        result[part] = mean_np[rows[part] - top, cols[part] - left]
    return result


def parse_stage1_spec(specs: list[str], device: torch.device) -> list[tuple[SegmentationModel, list[int], float, float]]:
    """Parse Stage-1 ensemble specs of form 'path/to/ckpt.pt:672,784:0.58[,0.82]'."""
    ensemble: list[tuple[SegmentationModel, list[int], float, float]] = []
    for spec in specs:
        parts = spec.split(":")
        ckpt_path = Path(parts[0])
        model, cfg = load_stage1_checkpoint(ckpt_path, device)
        if len(parts) >= 2 and parts[1]:
            scales = [int(x) for x in parts[1].split(",")]
        else:
            scales = [int(cfg["image_size"])]
        if len(parts) >= 3 and parts[2]:
            w_parts = [float(x) for x in parts[2].split(",")]
            w_gamut = w_parts[0]
            w_nogamut = w_parts[1] if len(w_parts) > 1 else w_parts[0]
        else:
            w_gamut = w_nogamut = 1.0
        ensemble.append((model, scales, w_gamut, w_nogamut))
    return ensemble


def cache_stage2(args: argparse.Namespace) -> None:
    device = torch.device("cuda")
    cache_dir: Path = args.cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    train_recs, val_recs = load_fold_records(args.data, fold=0, seed=args.seed)
    if args.smoke:
        train_recs = train_recs[:16]
    # Reserve 256 disjoint calibration images from the 4,500 Fold-0 training pool, fit Stage-2 on remaining 4,244!
    ranked = sorted(train_recs, key=lambda r: (r.fraction, r.image_id))
    rng_split = np.random.default_rng(96869)
    cal_cnt = 4 if args.smoke else 256
    cal_idx = {int(rng_split.choice(g)) for g in np.array_split(np.arange(len(ranked)), cal_cnt)}
    cal_recs = [ranked[i] for i in sorted(cal_idx)]
    fit_recs = [ranked[i] for i in range(len(ranked)) if i not in cal_idx]

    (cache_dir / "split.json").write_text(
        json.dumps(
            {
                "stage1_specs": args.stage1,
                "fit": [r.image_id for r in fit_recs],
                "calibration": [r.image_id for r in cal_recs],
                "validation": [r.image_id for r in val_recs],
                "patches": STAGE2_PATCHES,
                "side": STAGE2_SIDE,
                "radius": STAGE2_RADIUS,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    n_total = len(fit_recs) * STAGE2_PATCHES
    data_mm = np.lib.format.open_memmap(
        cache_dir / "native_uint8.npy", mode="w+", dtype=np.uint8, shape=(n_total, 4, STAGE2_SIDE, STAGE2_SIDE)
    )
    plg_mm = np.lib.format.open_memmap(
        cache_dir / "parent_logits.npy", mode="w+", dtype=np.float16, shape=(n_total, STAGE2_SIDE, STAGE2_SIDE)
    )
    bnd_mm = np.lib.format.open_memmap(
        cache_dir / "parent_band.npy", mode="w+", dtype=np.uint8, shape=(n_total, STAGE2_SIDE, STAGE2_SIDE)
    )

    ensemble = parse_stage1_spec(args.stage1, device)
    for i, rec in enumerate(tqdm(fit_recs, desc="[cache stage2 parent + native crops]", ncols=105)):
        with Image.open(rec.path) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        truth = decode_rle(rec.annotation, rec.height, rec.width)
        prob = predict_stage1_native_prob(ensemble, rgb, device, flip_tta=True)
        p_clamped = prob.clamp(1e-5, 1.0 - 1e-5)
        plg = torch.logit(p_clamped).cpu().numpy().astype(np.float32)

        c_rgb, c_plg, c_bnd = sample_native_patches(rgb, truth, plg, np.random.default_rng(96869 + i))
        sl = slice(i * STAGE2_PATCHES, (i + 1) * STAGE2_PATCHES)
        data_mm[sl] = c_rgb
        plg_mm[sl] = c_plg
        bnd_mm[sl] = c_bnd
        if (i + 1) % 128 == 0 or (i + 1) == len(fit_recs):
            data_mm.flush()
            plg_mm.flush()
            bnd_mm.flush()

    (cache_dir / "done.json").write_text(json.dumps({"fit_images": len(fit_recs), "total_crops": n_total}), encoding="utf-8")
    print(f"Cached {n_total} native crops across {len(fit_recs)} images in {cache_dir}", flush=True)


def train_stage2(args: argparse.Namespace) -> None:
    device = torch.device("cuda")
    cache_dir: Path = args.cache_dir
    out_dir: Path = args.output
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_split = json.loads((cache_dir / "split.json").read_text(encoding="utf-8"))
    n_fit = len(meta_split["fit"])

    lut = torch.from_numpy(YCBCR_UNION_LUT.reshape(-1)).to(device)
    members = [args.member] if args.member is not None else [0, 1]

    for member in members:
        seed = 96869 + 1009 * member
        torch.manual_seed(seed)
        model = RobustParentResidualExpert().to(device=device, memory_format=torch.channels_last).train()
        ema = ModelEMA(model, 0.995)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.003)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=4e-5)

        imgs_idx = np.arange(n_fit)
        imgs_idx = imgs_idx[imgs_idx % 8 != 4 * member]
        # Oversample smallest-quartile edited images (sorted first in ranked list!)
        weighted = np.concatenate((imgs_idx, imgs_idx[imgs_idx < max(1, n_fit // 4)]))
        crop_indices = (weighted[:, None] * STAGE2_PATCHES + np.arange(STAGE2_PATCHES)).reshape(-1)

        ds = Stage2CropDataset(cache_dir, crop_indices, seed=seed)
        history: list[float] = []
        for epoch in range(args.epochs):
            ds.epoch = epoch
            gen = torch.Generator().manual_seed(seed + epoch)
            loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=True, generator=gen)
            total_loss = 0.0
            seen = 0
            pbar = tqdm(loader, desc=f"[stage2 m{member} ep {epoch+1}/{args.epochs}]", ncols=105, leave=False)
            for rgb_t, tgt_t, plg_t, bnd_t, meta_t in pbar:
                rgb_t = rgb_t.to(device, non_blocking=True)
                tgt_t = tgt_t.to(device, non_blocking=True)
                plg_t = plg_t.to(device, non_blocking=True)
                bnd_t = bnd_t.to(device, non_blocking=True)
                meta_t = meta_t.to(device, non_blocking=True)

                feats = build_stage2_features(rgb_t, plg_t, meta_t[:, 0], meta_t[:, 1], lut)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    out = model(feats)
                    loss = stage2_loss(out, plg_t, bnd_t, tgt_t)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
                optimizer.step()
                ema.update(model)

                bsz = rgb_t.shape[0]
                total_loss += float(loss.detach()) * bsz
                seen += bsz
                pbar.set_postfix(loss=f"{total_loss / seen:.5f}", refresh=False)
            scheduler.step()
            history.append(total_loss / seen)
            print(f"Stage-2 member {member} epoch {epoch+1}/{args.epochs}: loss={history[-1]:.5f} ema={ema.updates}", flush=True)

        save_checkpoint(
            out_dir / f"member{member}_ema.pt",
            {"member": member, "widths": list(model.widths), "head": ema.state_dict()["shadow"], "history": history, "ema_updates": ema.updates},
        )


def load_stage2_experts(stage2_dir: Path, device: torch.device) -> list[RobustParentResidualExpert]:
    experts: list[RobustParentResidualExpert] = []
    for p in sorted(stage2_dir.glob("member*_ema.pt")):
        saved = torch.load(p, map_location="cpu", weights_only=True)
        m = RobustParentResidualExpert(tuple(saved["widths"])).to(device=device, memory_format=torch.channels_last).eval()
        m.load_trainable_state(saved["head"])
        experts.append(m)
    if not experts:
        raise FileNotFoundError(f"No member*_ema.pt checkpoints found in {stage2_dir}")
    return experts


def evaluate_full_pipeline(args: argparse.Namespace) -> None:
    device = torch.device("cuda")
    ensemble = parse_stage1_spec(args.stage1, device)
    experts = load_stage2_experts(args.stage2_dir, device) if args.stage2_dir else []
    lut = torch.from_numpy(YCBCR_UNION_LUT.reshape(-1)).to(device)

    _, val_recs = load_fold_records(args.data, fold=0, seed=args.seed)
    if args.limit:
        val_sorted = sorted(val_recs, key=lambda r: (r.fraction, r.image_id))
        step = max(1, len(val_sorted) // args.limit)
        val_recs = val_sorted[::step][: args.limit]

    strengths = (0.0, 0.75, 1.0, 1.15) if experts else (0.0,)
    logit_biases = (-0.45, -0.30, -0.15, 0.0)  # positive bias or negative threshold: z >= bias

    regimes = tuple(args.regimes)
    all_report: dict[str, dict] = {}

    for regime in regimes:
        grid = {(st, lb): [] for st in strengths for lb in logit_biases}
        for idx, rec in enumerate(tqdm(val_recs, desc=f"[full-eval {regime}]", ncols=105)):
            with Image.open(rec.path) as im:
                rgb_orig = np.asarray(im.convert("RGB"), dtype=np.uint8)
            truth = decode_rle(rec.annotation, rec.height, rec.width).astype(bool)
            rgb = make_eval_regime_rgb(rgb_orig, truth, 448700 + idx, regime)

            prob = predict_stage1_native_prob(ensemble, rgb, device, flip_tta=True)
            plg = torch.logit(prob.clamp(1e-5, 1.0 - 1e-5)).cpu().numpy().astype(np.float32)

            pts = editable_band_indices(plg >= -0.20, STAGE2_RADIUS) if experts else np.empty(0, dtype=np.int64)
            delta = predict_stage2_delta(experts, rgb, plg, pts, lut, device, dihedral_tta=True) if len(pts) else np.empty(0, dtype=np.float32)

            t_sum = int(truth.sum())
            for lb in logit_biases:
                base_mask = plg >= lb
                base_tp = int((base_mask & truth).sum())
                base_pred = int(base_mask.sum())
                if not len(pts):
                    iou, rc = binary_metrics(base_tp, base_pred, t_sum)
                    for st in strengths:
                        grid[(st, lb)].append((iou, rc))
                    continue
                t_pts = truth.ravel()[pts]
                b_pts = base_mask.ravel()[pts]
                out_tp = base_tp - int((b_pts & t_pts).sum())
                out_pred = base_pred - int(b_pts.sum())
                p_pts = plg.ravel()[pts]
                for st in strengths:
                    ed = (p_pts + st * delta) >= lb
                    iou, rc = binary_metrics(out_tp + int((ed & t_pts).sum()), out_pred + int(ed.sum()), t_sum)
                    grid[(st, lb)].append((iou, rc))

        best_cfg = None
        best_w30 = -1.0
        rows_cfg = []
        for (st, lb), pairs in grid.items():
            miou = float(np.mean([x[0] for x in pairs]))
            mrec = float(np.mean([x[1] for x in pairs]))
            w30 = 0.70 * miou + 0.30 * mrec
            w50 = 0.50 * miou + 0.50 * mrec
            entry = {"strength": st, "logit_threshold": lb, "miou": miou, "mrecall": mrec, "w30": w30, "w50": w50}
            rows_cfg.append(entry)
            if w30 > best_w30:
                best_w30 = w30
                best_cfg = entry
        parent_0 = next(e for e in rows_cfg if e["strength"] == 0.0 and e["logit_threshold"] == 0.0)
        all_report[regime] = {"stage1_thr0": parent_0, "best_w30": best_cfg, "grid": rows_cfg}
        assert best_cfg is not None
        print(
            f"=== {regime:12s} | Stage1(0.0): mIoU={parent_0['miou']:.5f} mRec={parent_0['mrecall']:.5f} "
            f"| Stage2 Best(st={best_cfg['strength']}, thr={best_cfg['logit_threshold']}): "
            f"mIoU={best_cfg['miou']:.5f} mRec={best_cfg['mrecall']:.5f} w30={best_cfg['w30']:.5f} w50={best_cfg['w50']:.5f} ===",
            flush=True,
        )

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(all_report, indent=2), encoding="utf-8")


def export_predictions(args: argparse.Namespace) -> None:
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite existing submission: {args.output}")
    if getattr(args, "preset", None):
        stage1_specs = PRESET_STAGE1[args.preset]
        stage2_dir = args.stage2_dir if args.stage2_dir is not None else DEFAULT_STAGE2_DIR
    else:
        if not args.stage1:
            raise ValueError("Provide either --preset {2nd-with-convnext,3rd-no-convnext} or --stage1 ...")
        stage1_specs = args.stage1
        stage2_dir = args.stage2_dir

    device = torch.device("cuda")
    ensemble = parse_stage1_spec(stage1_specs, device)
    experts = load_stage2_experts(stage2_dir, device) if stage2_dir else []
    lut = torch.from_numpy(YCBCR_UNION_LUT.reshape(-1)).to(device)
    records = discover_test_records(args.data, args.images)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_name(args.output.name + ".partial")
    n_gamut = 0
    with partial.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("ID", "Predicted"))
        for rec in tqdm(records, desc="[champion v2 predict]", ncols=105):
            with Image.open(rec.path) as im:
                rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
            if rgb.shape[:2] != (rec.height, rec.width):
                raise ValueError(f"Unexpected dimensions on {rec.image_id}")

            _, _, _, hg_img, _ = native_gamut_stats(rgb)
            if hg_img:
                n_gamut += 1
            eff_strength = args.strength if hg_img else args.strength_nogamut
            eff_thr = args.logit_threshold if hg_img else args.logit_threshold_nogamut

            prob = predict_stage1_native_prob(ensemble, rgb, device, flip_tta=True)
            plg = torch.logit(prob.clamp(1e-5, 1.0 - 1e-5)).cpu().numpy().astype(np.float32)
            mask = plg >= eff_thr
            if experts and eff_strength > 0.0:
                pts = editable_band_indices(plg >= min(0.0, eff_thr), STAGE2_RADIUS)
                if len(pts):
                    delta = predict_stage2_delta(experts, rgb, plg, pts, lut, device, dihedral_tta=True)
                    mask.ravel()[pts] = (plg.ravel()[pts] + eff_strength * delta) >= eff_thr
            writer.writerow((rec.image_id, encode_rle(mask.astype(np.uint8), "column")))
            stream.flush()
    os.replace(partial, args.output)
    print(
        f"Wrote {len(records)} predictions to {args.output} "
        f"(gamut={n_gamut}/{len(records)}, st={args.strength}/{args.strength_nogamut}, thr={args.logit_threshold}/{args.logit_threshold_nogamut})",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_tr1 = sub.add_parser("train-stage1")
    p_tr1.add_argument("--data", type=Path, default=ROOT / "dataset")
    p_tr1.add_argument("--arch", choices=("dino_l_reg", "dino_b_reg", "convnext_b", "convnext_t"), required=True)
    p_tr1.add_argument("--image-size", type=int, required=True)
    p_tr1.add_argument("--rank", type=int, default=16)
    p_tr1.add_argument("--fold", type=int, default=0)
    p_tr1.add_argument("--epochs", type=int, required=True)
    p_tr1.add_argument("--batch-size", type=int, default=4)
    p_tr1.add_argument("--accum", type=int, default=2)
    p_tr1.add_argument("--lr", type=float, default=2.5e-4)
    p_tr1.add_argument("--ema-decay", type=float, default=0.997)
    p_tr1.add_argument("--workers", type=int, default=8)
    p_tr1.add_argument("--seed", type=int, default=4487)
    p_tr1.add_argument("--init-weights", type=Path, default=None)
    p_tr1.add_argument("--resume", action="store_true")
    p_tr1.add_argument("--no-checkpointing", action="store_true")
    p_tr1.add_argument("--smoke", action="store_true")
    p_tr1.add_argument("--output", type=Path, required=True)

    p_c2 = sub.add_parser("cache-stage2")
    p_c2.add_argument("--data", type=Path, default=ROOT / "dataset")
    p_c2.add_argument("--stage1", nargs="+", required=True)
    p_c2.add_argument("--cache-dir", type=Path, required=True)
    p_c2.add_argument("--seed", type=int, default=4487)
    p_c2.add_argument("--smoke", action="store_true")

    p_tr2 = sub.add_parser("train-stage2")
    p_tr2.add_argument("--cache-dir", type=Path, required=True)
    p_tr2.add_argument("--output", type=Path, required=True)
    p_tr2.add_argument("--member", type=int, choices=(0, 1), default=None)
    p_tr2.add_argument("--epochs", type=int, default=20)
    p_tr2.add_argument("--batch-size", type=int, default=32)
    p_tr2.add_argument("--lr", type=float, default=9e-4)
    p_tr2.add_argument("--workers", type=int, default=8)

    p_ev = sub.add_parser("eval-all")
    p_ev.add_argument("--data", type=Path, default=ROOT / "dataset")
    p_ev.add_argument("--stage1", nargs="+", required=True)
    p_ev.add_argument("--stage2-dir", type=Path, default=None)
    p_ev.add_argument("--regimes", nargs="+", default=["clean", "grok_resized", "grok_same", "jpeg90"])
    p_ev.add_argument("--limit", type=int, default=None)
    p_ev.add_argument("--seed", type=int, default=4487)
    p_ev.add_argument("--report", type=Path, default=None)

    p_pr = sub.add_parser("predict")
    p_pr.add_argument("--data", type=Path, default=ROOT / "dataset")
    p_pr.add_argument("--images", type=Path, default=None)
    p_pr.add_argument(
        "--preset",
        choices=tuple(PRESET_STAGE1.keys()),
        default=None,
        help="2nd-with-convnext (2nd-place best model, with ConvNeXt-V2) or 3rd-no-convnext (3rd-place compact model, without ConvNeXt-V2).",
    )
    p_pr.add_argument("--stage1", nargs="+", default=None)
    p_pr.add_argument("--stage2-dir", type=Path, default=None)
    p_pr.add_argument("--strength", type=float, default=0.90)
    p_pr.add_argument("--strength-nogamut", type=float, default=0.0)
    p_pr.add_argument("--logit-threshold", type=float, default=-0.25)
    p_pr.add_argument("--logit-threshold-nogamut", type=float, default=-0.45)
    p_pr.add_argument("--output", type=Path, required=True)

    args = parser.parse_args()
    if args.cmd == "train-stage1":
        train_stage1(args)
    elif args.cmd == "cache-stage2":
        cache_stage2(args)
    elif args.cmd == "train-stage2":
        train_stage2(args)
    elif args.cmd == "eval-all":
        evaluate_full_pipeline(args)
    elif args.cmd == "predict":
        export_predictions(args)


if __name__ == "__main__":
    main()
