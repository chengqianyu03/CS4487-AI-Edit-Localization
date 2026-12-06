"""Champion v3 Pipeline: Dedicated Bayesian-LLR Multi-Backbone Ensemble + Wide D4 Stage-2 Refiner.

Key advances over Champion v2:
  1. 8-channel Physics Bayesian LLR Forensics: unobservable pixels (pure black/white/gray/flat Grok
     DC blocks) map strictly to LLR = 0.0 (neutral) instead of -1.0, eliminating Swiss-cheese holes
     while carving out observable zero-gamut hollow-ring interiors (-1.0) and normalizing Grok's
     diffuse gamut rates by image-specific fg_rate_est.
  2. Zero Whole-JPEG Dilution + Dual-Specialist Routing: Lossless images (has_gamut=True) use the
     100% lossless/Grok-specialist Champion v3 ensemble (2-Fold DINOv2-L-Reg4 @ 784,1008 + 2-Fold
     ConvNeXt-V2-Large 198M @ 832,1024); JPEG images (has_gamut=False) route automatically to the
     dedicated Champion v2 JPEG-trained ensemble (~0.80 mIoU).
  3. Realistic Smooth-Block Grok + Hollow-Ring Cutout Training Simulation in both Stage-1 & Stage-2.
  4. Wide-context (192x192 crop, dilations 1/2/4/8) 20-channel Stage-2 experts with 8x D4 TTA +
     conservative Physics-Safe Topological Guard.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import random
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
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

import localization  # noqa: F401
from champion_v2 import (
    PRESET_STAGE1 as V2_JPEG_PRESET,
    _load_torch_payload,
    discover_test_records,
    load_fold_records,
    parse_stage1_spec as parse_v2_spec,
    predict_stage1_native_prob as predict_v2_jpeg_prob,
)
from localization.data import PIXEL_MEAN, Record, decode_rle, encode_rle
from localization.ema import ModelEMA
from localization.forensics import YCBCR_UNION_LUT
from localization.forensics_v3 import (
    FORENSIC_V3_CHANNELS,
    GamutAnalysis,
    analyze_native_gamut,
    apply_v3_physics_guard,
    extract_bayesian_llr_forensics,
    make_v3_eval_regime,
    precompute_native_hf_and_grid_u8,
    simulate_v3_lossless_regime,
)
from localization.models.adn import SRMFilter
from localization.models.base import SegmentationModel
from localization.models.champion_v3 import (
    NATIVE_V3_CHANNELS,
    ChampionV3ConvNeXt,
    ChampionV3DinoReg,
    WideRobustResidualExpert,
)
from localization.training import binary_metrics, save_checkpoint

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"

STAGE2_V3_SIDE = 192
STAGE2_V3_MARGIN = 32
STAGE2_V3_PATCHES = 10
STAGE2_V3_RADIUS = 28
STAGE2_V3_TILE = 256
STAGE2_V3_HALO = 80


# ---------------------------------------------------------------------------
# Stage-1 v3 Dataset, Loss, Builder & Multi-Scale Native Prediction
# ---------------------------------------------------------------------------


class ChampionV3Stage1Dataset(Dataset[dict[str, Tensor]]):
    def __init__(self, records: list[Record], image_size: int, augment: bool, seed: int = 4487) -> None:
        self.image_size = image_size
        self.augment = augment
        self.seed = seed
        self.epoch = 0
        if augment:
            small = [r for r in records if 0.0 < r.fraction < 0.020]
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
            rgb_native = np.asarray(source.convert("RGB"), dtype=np.uint8)
        mask_u8 = decode_rle(record.annotation, record.height, record.width)

        if self.augment:
            rgb_aug, mask_u8 = simulate_v3_lossless_regime(rgb_native, mask_u8, rng_np)
        else:
            rgb_aug = rgb_native

        forensic_hw = extract_bayesian_llr_forensics(rgb_aug, (w, h))
        rgb_pil = Image.fromarray(rgb_aug).resize((w, h), Image.Resampling.BILINEAR)
        if self.augment and rng.random() < 0.30:
            for enhancer in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
                rgb_pil = enhancer(rgb_pil).enhance(rng.uniform(0.92, 1.08))

        pixels = torch.from_numpy(np.asarray(rgb_pil, dtype=np.float32)).permute(2, 0, 1) / 255.0
        image = torch.tensor(PIXEL_MEAN, dtype=torch.float32).reshape(3, 1, 1).div(255.0)
        image = image.expand(3, self.image_size, self.image_size).clone()
        image[:, :h, :w] = pixels

        forensic = torch.zeros((FORENSIC_V3_CHANNELS, self.image_size, self.image_size), dtype=torch.float32)
        forensic[:, :h, :w] = forensic_hw
        # Set padded region obs_box/fg_rate to -1 consistent with unobservable padding
        if h < self.image_size:
            forensic[3, h:, :] = -1.0
            forensic[7, h:, :] = -1.0
        if w < self.image_size:
            forensic[3, :, w:] = -1.0
            forensic[7, :, w:] = -1.0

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


def champion_v3_stage1_loss(logits: Tensor, target: Tensor, valid: Tensor) -> Tensor:
    logits, target, valid = logits.float(), target.float(), valid.float()
    high = F.max_pool2d(target, 5, 1, 2)
    low = -F.max_pool2d(-target, 5, 1, 2)
    edge = (high - low).clamp(0.0, 1.0)
    w_pix = (1.0 + 3.5 * edge) * valid
    bce_raw = F.binary_cross_entropy_with_logits(logits, target * valid, reduction="none")
    dims = (1, 2, 3)
    bce = (bce_raw * w_pix).sum(dims) / w_pix.sum(dims).clamp_min(1.0)

    prob = logits.sigmoid() * valid
    tgt = target * valid
    tp = (prob * tgt).sum(dims)
    fp = (prob * (1.0 - tgt)).sum(dims)
    fn = ((1.0 - prob) * tgt).sum(dims)

    soft_iou = 1.0 - (tp + 1.0) / (tp + fp + fn + 1.0)
    tversky = 1.0 - (tp + 1.0) / (tp + 0.47 * fp + 0.53 * fn + 1.0)
    return (bce + 0.65 * soft_iou + 0.35 * tversky).mean()


def build_v3_stage1_model(
    arch: str, image_size: int, rank: int = 16, pretrained: bool = True, grad_ckpt: bool = True
) -> SegmentationModel:
    if arch == "dino_l_reg":
        return ChampionV3DinoReg(
            image_size=image_size, backbone="dinov2_vitl14_reg", rank=rank, pretrained=pretrained, gradient_checkpointing=grad_ckpt
        )
    if arch == "convnext_l":
        return ChampionV3ConvNeXt(
            image_size=image_size, variant="large", pretrained=pretrained, gradient_checkpointing=grad_ckpt
        )
    if arch == "convnext_b":
        return ChampionV3ConvNeXt(
            image_size=image_size, variant="base", pretrained=pretrained, gradient_checkpointing=grad_ckpt
        )
    raise ValueError(f"Unknown v3 Stage-1 architecture: {arch}")


def v3_arch_divisor(arch: str) -> int:
    return 32 if arch.startswith("convnext_") else 14


def load_v3_stage1_checkpoint(path: Path, device: torch.device) -> tuple[SegmentationModel, dict]:
    saved = _load_torch_payload(path)
    cfg = saved["config"]
    need_pretrained = not cfg["arch"].startswith("convnext_")
    model = build_v3_stage1_model(
        cfg["arch"], cfg["image_size"], rank=cfg.get("rank", 16), pretrained=need_pretrained, grad_ckpt=False
    ).to(device).eval()
    state = saved["ema"]["shadow"] if saved.get("eval_ema") and saved.get("ema") else saved["model"]
    model.load_trainable_state(state)
    return model, cfg


def parse_v3_stage1_spec(specs: list[str], device: torch.device) -> list[tuple[SegmentationModel, list[int], float]]:
    ensemble: list[tuple[SegmentationModel, list[int], float]] = []
    for spec in specs:
        parts = spec.split(":")
        model, cfg = load_v3_stage1_checkpoint(Path(parts[0]), device)
        scales = [int(x) for x in parts[1].split(",")] if len(parts) >= 2 and parts[1] else [int(cfg["image_size"])]
        weight = float(parts[2]) if len(parts) >= 3 and parts[2] else 1.0
        ensemble.append((model, scales, weight))
    return ensemble


def prepare_v3_stage1_cpu_scales(
    rgb_native: NDArray[np.uint8],
    needed_sizes: list[int],
    ga: GamutAnalysis,
) -> dict[int, tuple[Tensor, Tensor, int, int]]:
    """Thread-safe pure-CPU builder for Stage-1 resized RGB & 8-ch forensic tensors."""
    orig_h, orig_w = rgb_native.shape[:2]
    pre_hf_grid = precompute_native_hf_and_grid_u8(rgb_native)
    rgb_pil = Image.fromarray(rgb_native)
    mean_cpu = torch.tensor(PIXEL_MEAN, dtype=torch.float32).reshape(1, 3, 1, 1).div(255.0)
    out: dict[int, tuple[Tensor, Tensor, int, int]] = {}
    for s in needed_sizes:
        sc = s / max(orig_h, orig_w)
        h, w = max(1, round(orig_h * sc)), max(1, round(orig_w * sc))
        f_hw = extract_bayesian_llr_forensics(
            rgb_native, (w, h), ga=ga, precomputed_hf_grid=pre_hf_grid
        )
        im_r = np.asarray(rgb_pil.resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32)
        pix = torch.from_numpy(im_r).permute(2, 0, 1).div(255.0)

        img_pad = mean_cpu.expand(1, 3, s, s).clone()
        img_pad[0, :, :h, :w] = pix
        for_pad = torch.zeros((1, FORENSIC_V3_CHANNELS, s, s), dtype=torch.float32)
        for_pad[0, :, :h, :w] = f_hw
        if h < s:
            for_pad[0, 3, h:, :] = -1.0
            for_pad[0, 7, h:, :] = -1.0
        if w < s:
            for_pad[0, 3, :, w:] = -1.0
            for_pad[0, 7, :, w:] = -1.0
        out[s] = (img_pad, for_pad, h, w)
    return out


@torch.inference_mode()
def predict_v3_stage1_native_logit(
    models_and_scales: list[tuple[SegmentationModel, list[int], float]],
    rgb_native: NDArray[np.uint8],
    device: torch.device,
    *,
    flip_tta: bool = True,
    ga: GamutAnalysis | None = None,
    prepared_cpu_scales: dict[int, tuple[Tensor, Tensor, int, int]] | None = None,
) -> Tensor:
    """Predict native-resolution Stage-1 logit map with Bayesian LLR forensics & gentle edge snap."""
    orig_h, orig_w = rgb_native.shape[:2]
    needed_sizes = sorted({s for _, scales, _ in models_and_scales for s in scales})
    if ga is None:
        ga = analyze_native_gamut(rgb_native)

    if prepared_cpu_scales is None:
        prepared_cpu_scales = prepare_v3_stage1_cpu_scales(rgb_native, needed_sizes, ga)

    scale_tensors: dict[int, tuple[Tensor, Tensor, int, int]] = {
        s: (
            prepared_cpu_scales[s][0].to(device, non_blocking=True),
            prepared_cpu_scales[s][1].to(device, non_blocking=True),
            prepared_cpu_scales[s][2],
            prepared_cpu_scales[s][3],
        )
        for s in needed_sizes
    }

    logit_sum: Tensor | None = None
    weight_sum = 0.0
    for model, scales, m_weight in models_and_scales:
        for s in scales:
            img_pad, for_pad, h, w = scale_tensors[s]
            model.image_size = s
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                if flip_tta:
                    img_f = img_pad.clone()
                    img_f[:, :, :h, :w] = img_f[:, :, :h, :w].flip(-1)
                    for_f = for_pad.clone()
                    for_f[:, :, :h, :w] = for_f[:, :, :h, :w].flip(-1)
                    out = model(torch.cat((img_pad, img_f), 0), torch.cat((for_pad, for_f), 0)).float()
                    lg_crop = 0.5 * (out[0:1, :, :h, :w] + out[1:2, :, :h, :w].flip(-1))
                else:
                    lg_crop = model(img_pad, for_pad)[:, :, :h, :w].float()
            lg_native = F.interpolate(lg_crop, size=(orig_h, orig_w), mode="bicubic", align_corners=False)[0, 0]
            logit_sum = (lg_native * m_weight) if logit_sum is None else (logit_sum + lg_native * m_weight)
            weight_sum += m_weight

    assert logit_sum is not None and weight_sum > 0
    mean_logit = logit_sum / weight_sum

    # Gentle observable-only boundary logit snapping when clean Step1X/Grok gamut exists
    if ga.has_gamut and ga.bg_est < 0.03:
        inv_t = torch.from_numpy(ga.inv.astype(np.float32)).to(device)
        obs_t = torch.from_numpy(ga.obs_strict).to(device)
        band = (mean_logit.abs() < 1.6) & obs_t
        target_rate = min(0.45, 0.5 * ga.fg_rate_est)
        mean_logit = torch.where(band, mean_logit + 0.35 * (inv_t - target_rate), mean_logit)
    return mean_logit


def evaluate_v3_stage1(
    models_and_scales: list[tuple[SegmentationModel, list[int], float]],
    val_records: list[Record],
    device: torch.device,
    regimes: tuple[str, ...] = ("clean", "smooth_grok", "hollow_ring"),
) -> dict[str, dict]:
    summary: dict[str, dict] = {}
    for regime in regimes:
        pairs = []
        for idx, rec in enumerate(tqdm(val_records, desc=f"[v3-val {regime}]", ncols=100, leave=False)):
            with Image.open(rec.path) as im:
                rgb0 = np.asarray(im.convert("RGB"), dtype=np.uint8)
            gt0 = decode_rle(rec.annotation, rec.height, rec.width).astype(bool)
            rgb, gt = make_v3_eval_regime(rgb0, gt0, 550_000 + idx, regime)
            ga = analyze_native_gamut(rgb)
            lg = predict_v3_stage1_native_logit(models_and_scales, rgb, device, flip_tta=True, ga=ga)
            s1_prob = lg.sigmoid().cpu().numpy()
            pred = apply_v3_physics_guard(lg.cpu().numpy() >= 0.0, s1_prob, rgb, ga=ga)
            pairs.append(binary_metrics(int((pred & gt).sum()), int(pred.sum()), int(gt.sum())))
        miou = float(np.mean([x[0] for x in pairs]))
        mrec = float(np.mean([x[1] for x in pairs]))
        w30 = 0.70 * miou + 0.30 * mrec
        summary[regime] = {"miou": miou, "mrecall": mrec, "w30": w30}
        print(f"  [{regime:12s}] mIoU={miou:.5f} | mRecall={mrec:.5f} | w30={w30:.5f}", flush=True)
    return summary


def train_v3_stage1(args: argparse.Namespace) -> None:
    device = torch.device("cuda")
    output: Path = args.output
    output.mkdir(parents=True, exist_ok=True)
    train_recs, val_recs = load_fold_records(args.data, fold=args.fold, seed=args.seed)
    if args.smoke:
        train_recs, val_recs = train_recs[:24], val_recs[:8]

    div = v3_arch_divisor(args.arch)
    if args.image_size % div:
        raise ValueError(f"--image-size {args.image_size} must be divisible by {div} for {args.arch}")

    model = build_v3_stage1_model(
        args.arch, args.image_size, rank=args.rank, pretrained=True, grad_ckpt=not args.no_checkpointing
    ).to(device)

    # Partial warm-start (transfers ViT LoRA / Bayar / decoder from v2 or lower-res v3 checkpoint!)
    if args.init_weights is not None:
        init_saved = _load_torch_payload(args.init_weights)
        init_state = init_saved["ema"]["shadow"] if init_saved.get("eval_ema") and init_saved.get("ema") else init_saved["model"]
        cur_tensors = model.training_tensors()
        matched = 0
        with torch.no_grad():
            for name, tensor in cur_tensors.items():
                if name in init_state and init_state[name].shape == tensor.shape:
                    tensor.copy_(init_state[name])
                    matched += 1
        print(
            f"Warm-started {matched}/{len(cur_tensors)} tensors from {args.init_weights} for {args.arch} @ {args.image_size}",
            flush=True,
        )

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

    cfg = {"arch": args.arch, "image_size": args.image_size, "rank": args.rank, "fold": args.fold, "seed": args.seed, "version": "v3"}
    start_epoch = 0
    best_metric = -math.inf

    resume_path = output / "last.pt"
    if getattr(args, "resume", False) and resume_path.is_file():
        saved = torch.load(resume_path, map_location="cpu", weights_only=True)
        model.load_trainable_state(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        ema.load_state_dict(saved["ema"])
        start_epoch = int(saved["epoch"])
        best_metric = float(saved["best_metric"])
        print(f"Resumed {output} from epoch {start_epoch}/{args.epochs} (best_metric={best_metric:.5f})", flush=True)
        if start_epoch >= args.epochs:
            print(f"Stage {output} already completed {start_epoch}/{args.epochs} epochs.", flush=True)
            return

    (output / "config.json").write_text(
        json.dumps({**cfg, "epochs": args.epochs, "lr": args.lr, "batch_size": args.batch_size}, indent=2),
        encoding="utf-8",
    )

    train_set = ChampionV3Stage1Dataset(train_recs, args.image_size, augment=True, seed=args.seed)
    val_sorted = sorted(val_recs, key=lambda r: (r.fraction, r.image_id))
    val_fast = val_recs if args.smoke else val_sorted[::5]  # 100 stratified Val images per epoch

    accum = max(1, args.accum)
    for epoch in range(start_epoch, args.epochs):
        train_set.epoch = epoch
        model.train()
        gen = torch.Generator().manual_seed(args.seed + epoch)
        loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=True, generator=gen)
        t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        seen = 0
        pbar = tqdm(loader, desc=f"[v3 {args.arch} s={args.image_size} f{args.fold} ep {epoch+1}/{args.epochs}]", ncols=110)
        total_batches = len(loader)
        for step, batch in enumerate(pbar, 1):
            imgs = batch["image"].to(device, non_blocking=True)
            fors = batch["forensic"].to(device, non_blocking=True)
            tgts = batch["target"].to(device, non_blocking=True)
            vals = batch["valid"].to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(imgs, fors)
                loss = champion_v3_stage1_loss(logits, tgts, vals)
            if not torch.isfinite(loss).item():
                raise FloatingPointError(f"Non-finite loss at ep {epoch+1} step {step}: {loss.item()}")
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

        is_last = (epoch + 1 == args.epochs)
        eval_sub = val_recs if (is_last and not args.smoke and args.fold == 0) else val_fast
        with ema.apply(model):
            model.eval()
            val_sum = evaluate_v3_stage1([(model, [args.image_size], 1.0)], eval_sub, device)

        composite = 0.45 * val_sum["clean"]["w30"] + 0.40 * val_sum["smooth_grok"]["w30"] + 0.15 * val_sum["hollow_ring"]["w30"]
        model_cpu = {k: v.bfloat16() if v.dtype == torch.float32 else v for k, v in model.trainable_state().items()}
        ema_state = ema.state_dict()
        ema_cpu = {
            "decay": ema_state["decay"],
            "updates": ema_state["updates"],
            "shadow": {k: v.bfloat16() if v.dtype == torch.float32 else v for k, v in ema_state["shadow"].items()},
        }
        if composite >= best_metric:
            best_metric = composite
            save_checkpoint(
                output / "best.pt",
                {"epoch": epoch + 1, "config": cfg, "ema": ema_cpu, "eval_ema": True, "best_metric": best_metric},
            )
        save_checkpoint(
            output / "final_ema.pt",
            {"epoch": epoch + 1, "config": cfg, "ema": ema_cpu, "eval_ema": True, "best_metric": composite},
        )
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
        row = {
            "epoch": epoch + 1,
            "train_loss": round(loss_sum / seen, 5),
            "train_sec": round(train_sec, 1),
            "composite": round(composite, 6),
            "clean_miou": round(val_sum["clean"]["miou"], 6),
            "smooth_grok_miou": round(val_sum["smooth_grok"]["miou"], 6),
            "hollow_ring_miou": round(val_sum["hollow_ring"]["miou"], 6),
        }
        with (output / "metrics.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        print(f"Epoch {epoch+1} summary: {json.dumps(row)}", flush=True)
        gc.collect()


# ---------------------------------------------------------------------------
# Stage-2 v3 Native 20-Channel Bayesian LLR Features, Caching, Training & D4 TTA
# ---------------------------------------------------------------------------


_SRM_V3: SRMFilter | None = None


def _get_srm_v3(device: torch.device) -> SRMFilter:
    global _SRM_V3
    if _SRM_V3 is None or next(_SRM_V3.buffers()).device != device:
        _SRM_V3 = SRMFilter().to(device).eval()
    return _SRM_V3


def build_stage2_v3_features(
    rgb_u8: Tensor,
    parent_logit: Tensor,
    bg_est: Tensor,
    fg_rate_est: Tensor,
    lut: Tensor,
) -> Tensor:
    """Build 20-channel native Bayesian LLR tensor for WideRobustResidualExpert."""
    b = rgb_u8.shape[0]
    bg = bg_est.view(b, 1, 1, 1).float()
    fg_r = fg_rate_est.view(b, 1, 1, 1).float().clamp(0.07, 0.76)

    red, green, blue = rgb_u8.unbind(1)
    idx = (red.int() << 16) + (green.int() << 8) + blue.int()
    inv = (~lut[idx.long()]).unsqueeze(1).float()

    cmin = rgb_u8.amin(1, keepdim=True)
    cmax = rgb_u8.amax(1, keepdim=True)
    rgb_f255 = rgb_u8.float()
    grad_max = (F.max_pool2d(rgb_f255, 3, 1, 1) - (-F.max_pool2d(-rgb_f255, 3, 1, 1))).amax(1, keepdim=True)
    obs = ((cmin >= 2) & (cmax <= 253) & ((cmax.int() - cmin.int()) >= 5) & (grad_max >= 2.0)).float()
    clipped_bw = ((cmin <= 2) | (cmax >= 253)).float()

    color = rgb_f255 / 255.0

    def pooled(v: Tensor, sz: int) -> Tensor:
        pad = sz // 2
        h_sum = F.avg_pool2d(v, (1, sz), stride=1, padding=(0, pad), count_include_pad=True) * float(sz)
        vh_sum = F.avg_pool2d(h_sum, (sz, 1), stride=1, padding=(pad, 0), count_include_pad=True) * float(sz)
        oh = torch.ones((1, 1, v.shape[-2], 1), device=v.device, dtype=v.dtype)
        ow = torch.ones((1, 1, 1, v.shape[-1]), device=v.device, dtype=v.dtype)
        ch = F.avg_pool2d(oh, (sz, 1), stride=1, padding=(pad, 0), count_include_pad=True) * float(sz)
        cw = F.avg_pool2d(ow, (1, sz), stride=1, padding=(0, pad), count_include_pad=True) * float(sz)
        return vh_sum / (ch * cw)

    detail3 = color - pooled(color, 3)
    detail9 = color - pooled(color, 9)
    chroma3 = torch.cat((detail3[:, :1] - detail3[:, 1:2], detail3[:, 2:3] - detail3[:, 1:2]), dim=1)
    srm2 = _get_srm_v3(rgb_u8.device)(color)[:, :2]

    # Exact pixel & multi-scale Bayesian LLR (strictly 0.0 where obs == 0!)
    llr_1 = obs * torch.where(inv > 0.5, 1.0, -torch.clamp(fg_r / 0.50, 0.25, 1.0))

    def _window_llr(sz: int, conf_denom: float) -> Tensor:
        inv_p = pooled(inv, sz)
        obs_p = pooled(obs, sz)
        conf = (obs_p / conf_denom).clamp(0.0, 1.0)
        rate = torch.where(obs_p > 0.02, ((inv_p - bg) / obs_p.clamp_min(0.04)).clamp(0.0, 1.0), torch.zeros_like(inv_p))
        norm_r = (rate / fg_r).clamp(0.0, 1.25)
        return conf * (2.4 * norm_r - 1.0).clamp(-1.0, 1.0)

    llr_17 = _window_llr(17, 0.20)
    llr_33 = _window_llr(33, 0.15)

    p_lg = parent_logit.unsqueeze(1).float()
    p_norm = (p_lg / 6.0).clamp(-1.0, 1.0)
    p_prob = 2.0 * p_lg.sigmoid() - 1.0

    feats = torch.cat(
        (
            2.0 * color - 1.0,                   # 0..2  (3)
            (32.0 * detail3).clamp(-1.0, 1.0),   # 3..5  (3)
            (16.0 * detail9).clamp(-1.0, 1.0),   # 6..8  (3)
            (48.0 * chroma3).clamp(-1.0, 1.0),   # 9..10 (2)
            srm2,                                # 11..12(2)
            llr_1,                               # 13    (1)
            llr_17,                              # 14    (1)
            llr_33,                              # 15    (1)
            2.0 * obs - 1.0,                     # 16    (1)
            p_norm,                              # 17    (1)
            p_prob,                              # 18    (1)
            2.0 * clipped_bw - 1.0,              # 19    (1)
        ),
        dim=1,
    )
    return feats.contiguous(memory_format=torch.channels_last)


def editable_v3_indices(mask: NDArray[np.bool_], radius: int = STAGE2_V3_RADIUS) -> NDArray[np.int64]:
    sz = 2 * radius + 1
    if torch.cuda.is_available():
        t = torch.as_tensor(np.ascontiguousarray(mask, dtype=np.float32), device="cuda").unsqueeze(0).unsqueeze(0)
        ph = F.pad(t, (radius, radius, 0, 0), mode="replicate")
        hi_h = F.max_pool2d(ph, (1, sz), 1)
        lo_h = -F.max_pool2d(-ph, (1, sz), 1)
        hi = F.max_pool2d(F.pad(hi_h, (0, 0, radius, radius), mode="replicate"), (sz, 1), 1)
        lo = -F.max_pool2d(-F.pad(lo_h, (0, 0, radius, radius), mode="replicate"), (sz, 1), 1)
        band = (hi != lo)[0, 0].cpu().numpy()
        return np.flatnonzero(band)
    return np.flatnonzero(
        ndimage.maximum_filter(mask, size=sz, mode="nearest")
        != ndimage.minimum_filter(mask, size=sz, mode="nearest")
    )


def sample_v3_patches(
    rgb: NDArray[np.uint8],
    truth: NDArray[np.uint8],
    parent_logits: NDArray[np.float32],
    rng: np.random.Generator,
) -> tuple[NDArray[np.uint8], NDArray[np.float16], NDArray[np.uint8]]:
    h, w = truth.shape
    gt_edge = np.flatnonzero(
        ndimage.maximum_filter(truth, size=3, mode="nearest") != ndimage.minimum_filter(truth, size=3, mode="nearest")
    )
    pred_mask = parent_logits >= 0.0
    disagree = np.flatnonzero(pred_mask != truth.astype(bool))
    colors = rgb.reshape(-1, 3)[gt_edge] if len(gt_edge) else np.empty((0, 3), dtype=np.uint8)
    hard_edge = (
        gt_edge[(colors.min(1) <= 4) | (colors.max(1) >= 251) | (np.ptp(colors, axis=1) <= 8)]
        if len(gt_edge)
        else gt_edge
    )
    pos = np.flatnonzero(truth)
    uni = rng.integers(truth.size, size=STAGE2_V3_PATCHES)

    def pick(pts: NDArray[np.int64], k: int) -> NDArray[np.int64]:
        return rng.choice(pts if len(pts) else uni, k, replace=True)

    centers = np.concatenate(
        (
            pick(gt_edge, 5),
            pick(disagree if len(disagree) else gt_edge, 2),
            pick(hard_edge if len(hard_edge) else gt_edge, 2),
            pick(pos, 1),
        )
    )
    band_full = np.zeros((h, w), dtype=np.uint8)
    band_full.ravel()[editable_v3_indices(pred_mask, STAGE2_V3_RADIUS)] = 1

    out_rgb_t = np.empty((STAGE2_V3_PATCHES, 4, STAGE2_V3_SIDE, STAGE2_V3_SIDE), dtype=np.uint8)
    out_plg = np.empty((STAGE2_V3_PATCHES, STAGE2_V3_SIDE, STAGE2_V3_SIDE), dtype=np.float16)
    out_bnd = np.empty((STAGE2_V3_PATCHES, STAGE2_V3_SIDE, STAGE2_V3_SIDE), dtype=np.uint8)

    for idx, (r0, c0) in enumerate(zip(*np.unravel_index(centers, (h, w)))):
        top = int(r0 - STAGE2_V3_SIDE // 2 + rng.integers(-28, 29))
        left = int(c0 - STAGE2_V3_SIDE // 2 + rng.integers(-28, 29))
        rr = np.arange(top, top + STAGE2_V3_SIDE).clip(0, h - 1)
        cc = np.arange(left, left + STAGE2_V3_SIDE).clip(0, w - 1)
        ix = np.ix_(rr, cc)
        out_rgb_t[idx, :3] = rgb[ix].transpose(2, 0, 1)
        valid_rc = ((top + np.arange(STAGE2_V3_SIDE) >= 0) & (top + np.arange(STAGE2_V3_SIDE) < h))[:, None] & (
            (left + np.arange(STAGE2_V3_SIDE) >= 0) & (left + np.arange(STAGE2_V3_SIDE) < w)
        )
        out_rgb_t[idx, 3] = np.where(valid_rc, truth[ix], 255)
        out_plg[idx] = np.clip(parent_logits[ix], -12.0, 12.0).astype(np.float16)
        out_bnd[idx] = band_full[ix]
    return out_rgb_t, out_plg, out_bnd


class Stage2V3CropDataset(Dataset[tuple[Tensor, Tensor, Tensor, Tensor, Tensor]]):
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

        pack = np.array(self._data[raw_idx], copy=True)
        plg = np.array(self._plg[raw_idx], dtype=np.float32, copy=True)
        bnd = np.array(self._bnd[raw_idx], dtype=np.uint8, copy=True)

        rgb_hwc = pack[:3].transpose(1, 2, 0)
        tgt = pack[3]
        valid_mask = tgt != 255
        clean_fg = (tgt == 1).astype(np.uint8)

        rgb_aug, mod_fg = simulate_v3_lossless_regime(rgb_hwc, clean_fg, rng)
        tgt = np.where(valid_mask, mod_fg, 255).astype(np.uint8)

        ga = analyze_native_gamut(rgb_aug)
        fg_r = float(ga.fg_rate_est) if ga.has_gamut else 0.35
        bg_e = float(ga.bg_est)

        # Realistic parent boundary jitter so Stage-2 learns to snap slightly shifted coarse contours
        if rng.random() < 0.40:
            if rng.random() < 0.5:
                plg = ndimage.gaussian_filter(plg, sigma=float(rng.uniform(0.6, 1.8)))
            plg = plg + float(rng.normal(0.0, 0.40))
            bnd = (
                ndimage.maximum_filter(plg >= 0.0, size=2 * STAGE2_V3_RADIUS + 1, mode="nearest")
                != ndimage.minimum_filter(plg >= 0.0, size=2 * STAGE2_V3_RADIUS + 1, mode="nearest")
            ).astype(np.uint8)

        k = int(rng.integers(4))
        flip = bool(rng.integers(2))
        rgb_t = torch.from_numpy(np.ascontiguousarray(rgb_aug.transpose(2, 0, 1)))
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

        meta = torch.tensor([bg_e, fg_r], dtype=torch.float32)
        return rgb_t, tgt_t, plg_t, bnd_t, meta


def stage2_v3_loss(output: Tensor, parent: Tensor, band: Tensor, target: Tensor) -> Tensor:
    mask_logit = parent.unsqueeze(1).float() + band.unsqueeze(1).float() * output[:, :1].float()
    boundary_logit = output[:, 1:2].float()

    valid = target != 255
    truth = (target == 1).float().unsqueeze(1)
    known = valid.float().unsqueeze(1)

    def edge(sz: int) -> Tensor:
        return F.max_pool2d(truth, sz, 1, sz // 2) - (-F.max_pool2d(-truth, sz, 1, sz // 2))

    core = (slice(None), slice(None), slice(STAGE2_V3_MARGIN, -STAGE2_V3_MARGIN), slice(STAGE2_V3_MARGIN, -STAGE2_V3_MARGIN))
    weights = ((1.0 + 3.5 * edge(5)) * known)[core]
    edge_truth = edge(3)[core]
    truth_c, known_c = truth[core], known[core]
    m_lg, b_lg = mask_logit[core], boundary_logit[core]

    bce = F.binary_cross_entropy_with_logits(m_lg, truth_c, reduction="none")
    per_crop = (weights * bce).sum((1, 2, 3)) / weights.sum((1, 2, 3)).clamp_min(1.0)

    prob = m_lg.sigmoid()
    tp = (prob * truth_c * known_c).sum((1, 2, 3))
    fp = (prob * (1.0 - truth_c) * known_c).sum((1, 2, 3))
    fn = ((1.0 - prob) * truth_c * known_c).sum((1, 2, 3))
    soft_iou = 1.0 - (tp + 1.0) / (tp + fp + fn + 1.0)
    with_fg = (truth_c * known_c).sum((1, 2, 3)) > 0

    edge_w = (1.0 + 4.0 * edge_truth) * known_c
    edge_bce = F.binary_cross_entropy_with_logits(b_lg, edge_truth, reduction="none")
    edge_l = (edge_bce * edge_w).sum((1, 2, 3)) / edge_w.sum((1, 2, 3)).clamp_min(1.0)
    return (per_crop + 0.35 * soft_iou * with_fg + 0.15 * edge_l).mean()


@torch.inference_mode()
def predict_stage2_v3_delta(
    experts: list[WideRobustResidualExpert],
    rgb: NDArray[np.uint8],
    parent_logits: NDArray[np.float32],
    points: NDArray[np.int64],
    lut: Tensor,
    device: torch.device,
    *,
    ga: GamutAnalysis | None = None,
    d8_tta: bool = True,
    tile_batch: int = 3,
) -> NDArray[np.float32]:
    result = np.empty(len(points), dtype=np.float32)
    if not len(points) or not experts:
        return result
    if ga is None:
        ga = analyze_native_gamut(rgb)
    if not ga.has_gamut:
        return np.zeros(len(points), dtype=np.float32)

    h, w = rgb.shape[:2]
    rows, cols = np.unravel_index(points, (h, w))
    across = (w + STAGE2_V3_TILE - 1) // STAGE2_V3_TILE
    blocks = (rows // STAGE2_V3_TILE) * across + cols // STAGE2_V3_TILE
    order = np.argsort(blocks, kind="stable")

    # Group tiles by side_hw (90%+ of tiles share exact 416x416 side_hw) so multiple tiles batch together!
    by_side: dict[int, list[tuple[NDArray[np.int64], int, int, int, int]]] = {}
    for part in np.split(order, 1 + np.flatnonzero(np.diff(blocks[order]))):
        blk = int(blocks[part[0]])
        top, left = (blk // across) * STAGE2_V3_TILE, (blk % across) * STAGE2_V3_TILE
        core_h, core_w = min(STAGE2_V3_TILE, h - top), min(STAGE2_V3_TILE, w - left)
        side_hw = max(
            2 * STAGE2_V3_HALO + 8 * ((core_h + 7) // 8),
            2 * STAGE2_V3_HALO + 8 * ((core_w + 7) // 8),
        )
        by_side.setdefault(side_hw, []).append((part, top, left, core_h, core_w))

    nv_per_tile = 8 if d8_tta else 2
    use_bf16 = device.type == "cuda"

    for side_hw, tile_items in by_side.items():
        for start in range(0, len(tile_items), tile_batch):
            chunk = tile_items[start : start + tile_batch]
            bt = len(chunk)
            patches_np = np.empty((bt, 3, side_hw, side_hw), dtype=np.uint8)
            priors_np = np.empty((bt, side_hw, side_hw), dtype=np.float32)
            for ti, (_, top, left, _, _) in enumerate(chunk):
                rr = np.arange(top - STAGE2_V3_HALO, top - STAGE2_V3_HALO + side_hw).clip(0, h - 1)
                cc = np.arange(left - STAGE2_V3_HALO, left - STAGE2_V3_HALO + side_hw).clip(0, w - 1)
                ix = np.ix_(rr, cc)
                patches_np[ti] = rgb[ix].transpose(2, 0, 1)
                priors_np[ti] = parent_logits[ix]

            patches_t = torch.from_numpy(patches_np).to(device, non_blocking=True)
            priors_t = torch.from_numpy(priors_np).to(device, non_blocking=True)
            bg_t = torch.full((bt,), float(ga.bg_est), dtype=torch.float32, device=device)
            fg_t = torch.full((bt,), float(ga.fg_rate_est), dtype=torch.float32, device=device)

            # All 20 Stage-2 feature channels (including symmetric q1/q2 SRM & separable box pools)
            # are 100% D4-equivariant: compute ONCE on [bt, 3, S, S] instead of [8*bt, 3, S, S]!
            feats_base = build_stage2_v3_features(patches_t, priors_t, bg_t, fg_t, lut)
            if use_bf16:
                feats_base = feats_base.to(dtype=torch.bfloat16)

            if d8_tta:
                views_f = []
                for k in range(4):
                    rk = feats_base.rot90(k, (-2, -1))
                    views_f.extend((rk, rk.flip(-1)))
                # Shape: [8, bt, 20, S, S] -> [8 * bt, 20, S, S]
                feats_all = torch.cat(views_f, dim=0).contiguous(memory_format=torch.channels_last)
            else:
                feats_all = torch.cat((feats_base, feats_base.flip(-1)), dim=0).contiguous(
                    memory_format=torch.channels_last
                )

            total_tiles = torch.zeros((bt, side_hw, side_hw), dtype=torch.float32, device=device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                for model in experts:
                    d_all = model(feats_all)[:, 0].float().view(nv_per_tile, bt, side_hw, side_hw)
                    if d8_tta:
                        for k in range(4):
                            total_tiles.add_(d_all[2 * k].rot90(-k, (-2, -1)))
                            total_tiles.add_(d_all[2 * k + 1].flip(-1).rot90(-k, (-2, -1)))
                    else:
                        total_tiles.add_(d_all[0])
                        total_tiles.add_(d_all[1].flip(-1))

            mean_chunk = (total_tiles / float(nv_per_tile * len(experts))).cpu().numpy()
            for ti, (part, top, left, core_h, core_w) in enumerate(chunk):
                tile_core = mean_chunk[
                    ti, STAGE2_V3_HALO : STAGE2_V3_HALO + core_h, STAGE2_V3_HALO : STAGE2_V3_HALO + core_w
                ]
                result[part] = tile_core[rows[part] - top, cols[part] - left]
    return result


def cache_v3_stage2(args: argparse.Namespace) -> None:
    device = torch.device("cuda")
    cache_dir: Path = args.cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    train_recs, val_recs = load_fold_records(args.data, fold=0, seed=args.seed)
    if args.smoke:
        train_recs = train_recs[:12]

    ranked = sorted(train_recs, key=lambda r: (r.fraction, r.image_id))
    n_total = len(ranked) * STAGE2_V3_PATCHES

    (cache_dir / "split.json").write_text(
        json.dumps(
            {
                "stage1_specs": args.stage1,
                "fit": [r.image_id for r in ranked],
                "validation": [r.image_id for r in val_recs],
                "patches": STAGE2_V3_PATCHES,
                "side": STAGE2_V3_SIDE,
                "radius": STAGE2_V3_RADIUS,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    data_mm = np.lib.format.open_memmap(
        cache_dir / "native_uint8.npy", mode="w+", dtype=np.uint8, shape=(n_total, 4, STAGE2_V3_SIDE, STAGE2_V3_SIDE)
    )
    plg_mm = np.lib.format.open_memmap(
        cache_dir / "parent_logits.npy", mode="w+", dtype=np.float16, shape=(n_total, STAGE2_V3_SIDE, STAGE2_V3_SIDE)
    )
    bnd_mm = np.lib.format.open_memmap(
        cache_dir / "parent_band.npy", mode="w+", dtype=np.uint8, shape=(n_total, STAGE2_V3_SIDE, STAGE2_V3_SIDE)
    )

    ensemble = parse_v3_stage1_spec(args.stage1, device)
    for i, rec in enumerate(tqdm(ranked, desc="[cache v3 stage2 parent + 192x192 crops]", ncols=105)):
        with Image.open(rec.path) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        truth = decode_rle(rec.annotation, rec.height, rec.width)
        ga = analyze_native_gamut(rgb)
        plg = predict_v3_stage1_native_logit(ensemble, rgb, device, flip_tta=True, ga=ga).cpu().numpy().astype(np.float32)

        c_rgb, c_plg, c_bnd = sample_v3_patches(rgb, truth, plg, np.random.default_rng(196869 + i))
        sl = slice(i * STAGE2_V3_PATCHES, (i + 1) * STAGE2_V3_PATCHES)
        data_mm[sl] = c_rgb
        plg_mm[sl] = c_plg
        bnd_mm[sl] = c_bnd
        if (i + 1) % 128 == 0 or (i + 1) == len(ranked):
            data_mm.flush()
            plg_mm.flush()
            bnd_mm.flush()
    print(f"Cached {n_total} 192x192 crops across {len(ranked)} images in {cache_dir}", flush=True)


def train_v3_stage2(args: argparse.Namespace) -> None:
    device = torch.device("cuda")
    cache_dir: Path = args.cache_dir
    out_dir: Path = args.output
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_split = json.loads((cache_dir / "split.json").read_text(encoding="utf-8"))
    n_fit = len(meta_split["fit"])

    lut = torch.from_numpy(YCBCR_UNION_LUT.reshape(-1)).to(device)
    members = [args.member] if args.member is not None else list(range(args.num_members))

    for member in members:
        done_ckpt = out_dir / f"member{member}_ema.pt"
        if getattr(args, "resume", False) and done_ckpt.is_file():
            print(f"Skipping already completed Stage-2 v3 member {member}: {done_ckpt}", flush=True)
            continue
        seed = 196869 + 1009 * member
        torch.manual_seed(seed)
        model = WideRobustResidualExpert().to(device=device, memory_format=torch.channels_last).train()
        ema = ModelEMA(model, 0.995)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.003)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=4e-5)

        imgs_idx = np.arange(n_fit)
        imgs_idx = imgs_idx[(imgs_idx % 8) != (2 * (member % 4))]
        weighted = np.concatenate((imgs_idx, imgs_idx[imgs_idx < max(1, n_fit // 4)]))
        crop_indices = (weighted[:, None] * STAGE2_V3_PATCHES + np.arange(STAGE2_V3_PATCHES)).reshape(-1)

        ds = Stage2V3CropDataset(cache_dir, crop_indices, seed=seed)
        history: list[float] = []
        for epoch in range(args.epochs):
            ds.epoch = epoch
            gen = torch.Generator().manual_seed(seed + epoch)
            loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=True, generator=gen)
            total_loss = 0.0
            seen = 0
            pbar = tqdm(loader, desc=f"[v3-stage2 m{member} ep {epoch+1}/{args.epochs}]", ncols=105, leave=False)
            for rgb_t, tgt_t, plg_t, bnd_t, meta_t in pbar:
                rgb_t = rgb_t.to(device, non_blocking=True)
                tgt_t = tgt_t.to(device, non_blocking=True)
                plg_t = plg_t.to(device, non_blocking=True)
                bnd_t = bnd_t.to(device, non_blocking=True)
                meta_t = meta_t.to(device, non_blocking=True)

                feats = build_stage2_v3_features(rgb_t, plg_t, meta_t[:, 0], meta_t[:, 1], lut)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    out = model(feats)
                    loss = stage2_v3_loss(out, plg_t, bnd_t, tgt_t)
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
            print(f"Stage-2 v3 member {member} epoch {epoch+1}/{args.epochs}: loss={history[-1]:.5f} ema={ema.updates}", flush=True)

        ema_shadow_bf16 = {k: v.bfloat16() if v.dtype == torch.float32 else v for k, v in ema.state_dict()["shadow"].items()}
        save_checkpoint(
            out_dir / f"member{member}_ema.pt",
            {"member": member, "widths": list(model.widths), "head": ema_shadow_bf16, "history": history, "ema_updates": ema.updates},
        )


def load_v3_stage2_experts(stage2_dir: Path, device: torch.device) -> list[WideRobustResidualExpert]:
    experts: list[WideRobustResidualExpert] = []
    for p in sorted(stage2_dir.glob("member*_ema.pt")):
        saved = _load_torch_payload(p)
        m = WideRobustResidualExpert(tuple(saved["widths"])).to(device=device, memory_format=torch.channels_last).eval()
        m.load_trainable_state(saved["head"])
        experts.append(m)
    if not experts:
        raise FileNotFoundError(f"No member*_ema.pt found in {stage2_dir}")
    return experts


def evaluate_v3_full(args: argparse.Namespace) -> None:
    device = torch.device("cuda")
    ensemble = parse_v3_stage1_spec(args.stage1, device)
    experts = load_v3_stage2_experts(args.stage2_dir, device) if args.stage2_dir else []
    lut = torch.from_numpy(YCBCR_UNION_LUT.reshape(-1)).to(device)

    _, val_recs = load_fold_records(args.data, fold=0, seed=args.seed)
    if args.limit:
        val_sorted = sorted(val_recs, key=lambda r: (r.fraction, r.image_id))
        step = max(1, len(val_sorted) // args.limit)
        val_recs = val_sorted[::step][: args.limit]

    strengths = (0.0, 0.85, 1.0) if experts else (0.0,)
    thresholds = (-0.15, 0.0, 0.12)
    report: dict[str, dict] = {}

    for regime in args.regimes:
        grid = {(st, thr, guard): [] for st in strengths for thr in thresholds for guard in (False, True)}
        for idx, rec in enumerate(tqdm(val_recs, desc=f"[v3-full {regime}]", ncols=105)):
            with Image.open(rec.path) as im:
                rgb0 = np.asarray(im.convert("RGB"), dtype=np.uint8)
            gt0 = decode_rle(rec.annotation, rec.height, rec.width).astype(bool)
            rgb, gt = make_v3_eval_regime(rgb0, gt0, 550_000 + idx, regime)
            ga = analyze_native_gamut(rgb)

            lg_t = predict_v3_stage1_native_logit(ensemble, rgb, device, flip_tta=True, ga=ga)
            plg = lg_t.cpu().numpy().astype(np.float32)
            s1_prob = lg_t.sigmoid().cpu().numpy().astype(np.float32)

            pts = editable_v3_indices(plg >= -0.15, STAGE2_V3_RADIUS) if experts else np.empty(0, dtype=np.int64)
            delta = (
                predict_stage2_v3_delta(experts, rgb, plg, pts, lut, device, ga=ga, d8_tta=True)
                if len(pts)
                else np.empty(0, dtype=np.float32)
            )
            tsum = int(gt.sum())
            for st in strengths:
                for thr in thresholds:
                    raw_m = (plg >= thr).copy()
                    if st > 0.0 and len(pts):
                        raw_m.ravel()[pts] = (plg.ravel()[pts] + st * delta) >= thr
                    grid[(st, thr, False)].append(binary_metrics(int((raw_m & gt).sum()), int(raw_m.sum()), tsum))
                    grd_m = apply_v3_physics_guard(raw_m, s1_prob, rgb, ga=ga)
                    grid[(st, thr, True)].append(binary_metrics(int((grd_m & gt).sum()), int(grd_m.sum()), tsum))

        rows = []
        best = None
        for (st, thr, guard), pairs in grid.items():
            miou = float(np.mean([x[0] for x in pairs]))
            mrec = float(np.mean([x[1] for x in pairs]))
            w30 = 0.70 * miou + 0.30 * mrec
            w50 = 0.50 * miou + 0.50 * mrec
            entry = {"strength": st, "logit_threshold": thr, "guard": guard, "miou": miou, "mrecall": mrec, "w30": w30, "w50": w50}
            rows.append(entry)
            if best is None or w30 > best["w30"]:
                best = entry
        s1_base = next(e for e in rows if e["strength"] == 0.0 and e["logit_threshold"] == 0.0 and not e["guard"])
        report[regime] = {"stage1_raw": s1_base, "best_w30": best, "grid": rows}
        assert best is not None
        print(
            f"=== {regime:12s} | S1: mIoU={s1_base['miou']:.5f} mRec={s1_base['mrecall']:.5f} "
            f"| V3 Best(st={best['strength']}, thr={best['logit_threshold']}, guard={best['guard']}): "
            f"mIoU={best['miou']:.5f} mRec={best['mrecall']:.5f} w30={best['w30']:.5f} w50={best['w50']:.5f} ===",
            flush=True,
        )
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")


def export_v3_predictions(args: argparse.Namespace) -> None:
    if args.output.exists():
        print(f"Submission already exists, skipping: {args.output}", flush=True)
        return
    if getattr(args, "auto_calibrate_from", None) and Path(args.auto_calibrate_from).is_file():
        rep = json.loads(Path(args.auto_calibrate_from).read_text(encoding="utf-8"))
        if "clean" in rep and "smooth_grok" in rep:
            c_grid = {(e["strength"], e["logit_threshold"], e["guard"]): e["w30"] for e in rep["clean"]["grid"]}
            g_grid = {(e["strength"], e["logit_threshold"], e["guard"]): e["w30"] for e in rep["smooth_grok"]["grid"]}
            best_key = max(c_grid.keys(), key=lambda k: 0.55 * c_grid[k] + 0.45 * g_grid.get(k, c_grid[k]))
            args.strength = float(best_key[0])
            args.logit_threshold = float(best_key[1]) + float(getattr(args, "threshold_offset", 0.0))
            args.no_guard = not bool(best_key[2])
            print(
                f"Auto-calibrated from {args.auto_calibrate_from}: strength={args.strength}, "
                f"logit_threshold={args.logit_threshold:.3f}, guard={not args.no_guard}",
                flush=True,
            )
    device = torch.device("cuda")
    ensemble = parse_v3_stage1_spec(args.stage1, device)
    experts = load_v3_stage2_experts(args.stage2_dir, device) if args.stage2_dir else []
    lut = torch.from_numpy(YCBCR_UNION_LUT.reshape(-1)).to(device)
    records = discover_test_records(args.data, args.images)

    # Lazy-loaded Champion v2 JPEG specialist ensemble if any gamut-absent/JPEG image is encountered
    jpeg_specialist = None
    needed_sizes = sorted({s for _, scales, _ in ensemble for s in scales})

    def _prefetch_one(rec: Record) -> tuple[Record, NDArray[np.uint8], GamutAnalysis, dict[int, tuple[Tensor, Tensor, int, int]] | None]:
        with Image.open(rec.path) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        if rgb.shape[:2] != (rec.height, rec.width):
            raise ValueError(f"Dimension mismatch on {rec.image_id}")
        ga = analyze_native_gamut(rgb)
        prep = prepare_v3_stage1_cpu_scales(rgb, needed_sizes, ga) if ga.has_gamut else None
        return rec, rgb, ga, prep

    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_name(args.output.name + ".partial")
    n_gamut = 0
    prefetch_workers = 4
    prefetch_depth = 8

    with partial.open("x", encoding="utf-8", newline="") as stream, ThreadPoolExecutor(max_workers=prefetch_workers) as pool:
        writer = csv.writer(stream)
        writer.writerow(("ID", "Predicted"))
        q: deque[Future] = deque()
        it = iter(records)
        for _ in range(min(prefetch_depth, len(records))):
            q.append(pool.submit(_prefetch_one, next(it)))

        pbar = tqdm(range(len(records)), desc="[champion v3 predict]", ncols=105)
        for _ in pbar:
            rec, rgb, ga, prep = q.popleft().result()
            try:
                q.append(pool.submit(_prefetch_one, next(it)))
            except StopIteration:
                pass

            if ga.has_gamut:
                n_gamut += 1
                lg_t = predict_v3_stage1_native_logit(
                    ensemble, rgb, device, flip_tta=True, ga=ga, prepared_cpu_scales=prep
                )
                plg = lg_t.cpu().numpy().astype(np.float32)
                mask = plg >= args.logit_threshold
                if experts and args.strength > 0.0:
                    pts = editable_v3_indices(plg >= min(0.0, args.logit_threshold), STAGE2_V3_RADIUS)
                    if len(pts):
                        delta = predict_stage2_v3_delta(experts, rgb, plg, pts, lut, device, ga=ga, d8_tta=True)
                        mask.ravel()[pts] = (plg.ravel()[pts] + args.strength * delta) >= args.logit_threshold
                if not args.no_guard:
                    s1_prob = lg_t.sigmoid().cpu().numpy().astype(np.float32)
                    mask = apply_v3_physics_guard(mask, s1_prob, rgb, ga=ga)
            else:
                if jpeg_specialist is None:
                    jpeg_specialist = parse_v2_spec(V2_JPEG_PRESET["2nd-with-convnext"], device)
                prob_j = predict_v2_jpeg_prob(jpeg_specialist, rgb, device, flip_tta=True)
                plg_j = torch.logit(prob_j.clamp(1e-5, 1.0 - 1e-5)).cpu().numpy().astype(np.float32)
                mask = plg_j >= -0.45

            writer.writerow((rec.image_id, encode_rle(mask.astype(np.uint8), "column")))
            stream.flush()
    os.replace(partial, args.output)
    print(f"Wrote {len(records)} Champion v3 masks to {args.output} (lossless_specialist={n_gamut}/{len(records)})", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("train-stage1")
    p1.add_argument("--data", type=Path, default=ROOT / "dataset")
    p1.add_argument("--arch", choices=("dino_l_reg", "convnext_l", "convnext_b"), required=True)
    p1.add_argument("--image-size", type=int, required=True)
    p1.add_argument("--rank", type=int, default=16)
    p1.add_argument("--fold", type=int, default=0)
    p1.add_argument("--epochs", type=int, required=True)
    p1.add_argument("--batch-size", type=int, default=4)
    p1.add_argument("--accum", type=int, default=2)
    p1.add_argument("--lr", type=float, default=2e-4)
    p1.add_argument("--ema-decay", type=float, default=0.996)
    p1.add_argument("--workers", type=int, default=8)
    p1.add_argument("--seed", type=int, default=4487)
    p1.add_argument("--init-weights", type=Path, default=None)
    p1.add_argument("--resume", action="store_true")
    p1.add_argument("--no-checkpointing", action="store_true")
    p1.add_argument("--smoke", action="store_true")
    p1.add_argument("--output", type=Path, required=True)

    pc2 = sub.add_parser("cache-stage2")
    pc2.add_argument("--data", type=Path, default=ROOT / "dataset")
    pc2.add_argument("--stage1", nargs="+", required=True)
    pc2.add_argument("--cache-dir", type=Path, required=True)
    pc2.add_argument("--seed", type=int, default=4487)
    pc2.add_argument("--smoke", action="store_true")

    pt2 = sub.add_parser("train-stage2")
    pt2.add_argument("--cache-dir", type=Path, required=True)
    pt2.add_argument("--output", type=Path, required=True)
    pt2.add_argument("--member", type=int, default=None)
    pt2.add_argument("--num-members", type=int, default=3)
    pt2.add_argument("--epochs", type=int, default=20)
    pt2.add_argument("--batch-size", type=int, default=24)
    pt2.add_argument("--lr", type=float, default=9e-4)
    pt2.add_argument("--workers", type=int, default=8)
    pt2.add_argument("--resume", action="store_true")

    pev = sub.add_parser("eval-all")
    pev.add_argument("--data", type=Path, default=ROOT / "dataset")
    pev.add_argument("--stage1", nargs="+", required=True)
    pev.add_argument("--stage2-dir", type=Path, default=None)
    pev.add_argument("--regimes", nargs="+", default=["clean", "smooth_grok", "hollow_ring"])
    pev.add_argument("--limit", type=int, default=None)
    pev.add_argument("--seed", type=int, default=4487)
    pev.add_argument("--report", type=Path, default=None)

    ppr = sub.add_parser("predict")
    ppr.add_argument("--data", type=Path, default=ROOT / "dataset")
    ppr.add_argument("--images", type=Path, default=None)
    ppr.add_argument("--stage1", nargs="+", required=True)
    ppr.add_argument("--stage2-dir", type=Path, default=None)
    ppr.add_argument("--strength", type=float, default=0.95)
    ppr.add_argument("--logit-threshold", type=float, default=0.0)
    ppr.add_argument("--threshold-offset", type=float, default=0.0)
    ppr.add_argument("--auto-calibrate-from", type=Path, default=None)
    ppr.add_argument("--no-guard", action="store_true")
    ppr.add_argument("--output", type=Path, required=True)

    args = parser.parse_args()
    if args.cmd == "train-stage1":
        train_v3_stage1(args)
    elif args.cmd == "cache-stage2":
        cache_v3_stage2(args)
    elif args.cmd == "train-stage2":
        train_v3_stage2(args)
    elif args.cmd == "eval-all":
        evaluate_v3_full(args)
    elif args.cmd == "predict":
        export_v3_predictions(args)


if __name__ == "__main__":
    main()
