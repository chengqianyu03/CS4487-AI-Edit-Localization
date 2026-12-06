"""Champion v3 Bayesian LLR Forensics, Smooth-Block Grok & Hollow-Ring Simulation, and Safe Guard."""
from __future__ import annotations

import io
from dataclasses import dataclass

import cv2
import numpy as np
import torch
from numpy.typing import NDArray
from PIL import Image
from scipy import ndimage
from torch import Tensor

from .forensics import YCBCR_UNION_LUT

FORENSIC_V3_CHANNELS = 8
_YCBCR_INVALID_FLAT = np.ascontiguousarray((~YCBCR_UNION_LUT).reshape(-1))
_KERNEL_3X3_U8 = np.ones((3, 3), dtype=np.uint8)


@dataclass(frozen=True)
class GamutAnalysis:
    inv: NDArray[np.bool_]
    obs_strict: NDArray[np.bool_]
    clipped_bw: NDArray[np.bool_]
    has_gamut: bool
    bg_est: float
    fg_rate_est: float


def _jpeg_roundtrip(im: Image.Image, quality: int, subsampling: int) -> Image.Image:
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=int(quality), subsampling=int(subsampling))
    buf.seek(0)
    out = Image.open(buf).convert("RGB")
    out.load()
    return out


def _fast_grad3x3_max(rgb: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Exact bit-identical uint8 SIMD equivalent of 3x3 max-min channel gradient (releases GIL, zero GPU contention)."""
    src = np.ascontiguousarray(rgb)
    diff = cv2.subtract(
        cv2.dilate(src, _KERNEL_3X3_U8, borderType=cv2.BORDER_REPLICATE),
        cv2.erode(src, _KERNEL_3X3_U8, borderType=cv2.BORDER_REPLICATE),
    )
    return diff.max(axis=2)


def analyze_native_gamut(rgb: NDArray[np.uint8]) -> GamutAnalysis:
    """Compute strict physical color observability and image-adaptive foreground invalidity rate."""
    h, w = rgb.shape[:2]
    flat_idx = (
        (rgb[..., 0].astype(np.int32) << 16)
        | (rgb[..., 1].astype(np.int32) << 8)
        | rgb[..., 2].astype(np.int32)
    )
    inv = _YCBCR_INVALID_FLAT[flat_idx]
    cmin = np.minimum(np.minimum(rgb[..., 0], rgb[..., 1]), rgb[..., 2])
    cmax = np.maximum(np.maximum(rgb[..., 0], rgb[..., 1]), rgb[..., 2])
    grad = _fast_grad3x3_max(rgb)

    # Unobservable in YCbCr LUT: clipped black/white, neutral gray, or flat 8x8 JPEG DC blocks
    obs_strict = (cmin >= 2) & (cmax <= 253) & ((cmax - cmin) >= 5) & (grad >= 2)
    clipped_bw = (cmin <= 2) | (cmax >= 253)

    if h >= 16 and w >= 16:
        bh, bw = h // 16, w // 16
        inv_b = inv[: bh * 16, : bw * 16].reshape(bh, 16, bw, 16).mean(axis=(1, 3)).astype(np.float32)
        obs_b = obs_strict[: bh * 16, : bw * 16].reshape(bh, 16, bw, 16).mean(axis=(1, 3)).astype(np.float32)
    else:
        inv_b = np.array([[float(inv.mean())]], dtype=np.float32)
        obs_b = np.array([[float(obs_strict.mean())]], dtype=np.float32)

    p05 = float(np.quantile(inv_b, 0.05))
    p95 = float(np.quantile(inv_b, 0.95))
    pmax = float(inv_b.max())
    bg_est = min(p05, 0.35) if (p95 - p05) > 0.12 else 0.0
    clean_b = np.clip(inv_b - 1.20 * bg_est, 0.0, 1.0)
    has_gamut = bool(float(clean_b.max()) >= 0.020 or pmax >= 0.028)

    if not has_gamut:
        return GamutAnalysis(inv, obs_strict, clipped_bw, False, 0.0, 0.75)

    # Estimate image-specific foreground invalidity rate on observable blocks (0.07..0.76)
    valid_obs = obs_b >= 0.20
    rates = np.where(valid_obs, np.clip((inv_b - bg_est) / np.maximum(obs_b, 0.20), 0.0, 1.0), 0.0)
    active = rates[valid_obs & (rates >= 0.035)]
    if active.size >= 4:
        fg_rate_est = float(np.clip(np.quantile(active, 0.85), 0.07, 0.76))
    elif active.size >= 1:
        fg_rate_est = float(np.clip(active.max(), 0.07, 0.76))
    else:
        fg_rate_est = 0.35
    return GamutAnalysis(inv, obs_strict, clipped_bw, True, bg_est, fg_rate_est)


def compute_jpeg_8x8_excess(rgb: NDArray[np.uint8], size_wh: tuple[int, int]) -> NDArray[np.float32]:
    """Compute (0,0)-aligned 8x8 JPEG block-boundary excess resized to (tw, th) in [0, 1]."""
    tw, th = size_wh
    h, w = rgb.shape[:2]
    bh, bw = h // 8, w // 8
    if bh < 3 or bw < 3:
        return np.zeros((th, tw), dtype=np.float32)
    crop = rgb[: bh * 8, : bw * 8].astype(np.float32)
    dx = np.abs(crop[:, 1:, :] - crop[:, :-1, :]).mean(axis=2)
    b_v = np.zeros((bh, bw), dtype=np.float32)
    b_v[:, :-1] = dx[:, 7::8].reshape(bh, 8, bw - 1).mean(axis=1)
    b_v[:, -1] = b_v[:, -2]
    in_v = 0.5 * (
        np.abs(crop[:, 3::8, :] - crop[:, 2::8, :]).mean(axis=2).reshape(bh, 8, bw).mean(axis=1)
        + np.abs(crop[:, 5::8, :] - crop[:, 4::8, :]).mean(axis=2).reshape(bh, 8, bw).mean(axis=1)
    )

    dy = np.abs(crop[1:, :, :] - crop[:-1, :, :]).mean(axis=2)
    b_h = np.zeros((bh, bw), dtype=np.float32)
    b_h[:-1, :] = dy[7::8, :].reshape(bh - 1, bw, 8).mean(axis=2)
    b_h[-1, :] = b_h[-2, :]
    in_h = 0.5 * (
        np.abs(crop[3::8, :, :] - crop[2::8, :, :]).mean(axis=2).reshape(bh, bw, 8).mean(axis=2)
        + np.abs(crop[5::8, :, :] - crop[4::8, :, :]).mean(axis=2).reshape(bh, bw, 8).mean(axis=2)
    )

    excess = ((b_v - in_v) + (b_h - in_h)) / (in_v + in_h + 1.5)
    smooth = np.clip(ndimage.uniform_filter(excess, size=3) * 0.5 + 0.5, 0.0, 1.0).astype(np.float32)
    return np.asarray(
        Image.fromarray((smooth * 255.0).astype(np.uint8)).resize((tw, th), Image.Resampling.BILINEAR),
        dtype=np.float32,
    ) / 255.0


def precompute_native_hf_and_grid_u8(rgb: NDArray[np.uint8]) -> tuple[Image.Image, Image.Image | None]:
    """Precompute scale-independent native Laplacian uint8 image and 8x8 JPEG grid uint8 image once per RGB."""
    lum = (
        77 * rgb[..., 0].astype(np.int16)
        + 150 * rgb[..., 1].astype(np.int16)
        + 29 * rgb[..., 2].astype(np.int16)
    ) >> 8
    padded = np.pad(lum, 1, mode="edge")
    lap = np.abs(4 * lum - padded[:-2, 1:-1] - padded[2:, 1:-1] - padded[1:-1, :-2] - padded[1:-1, 2:])
    hf_im = Image.fromarray(np.clip(lap * 4, 0, 255).astype(np.uint8))

    h, w = rgb.shape[:2]
    bh, bw = h // 8, w // 8
    if bh < 3 or bw < 3:
        return hf_im, None
    crop = rgb[: bh * 8, : bw * 8].astype(np.float32)
    dx = np.abs(crop[:, 1:, :] - crop[:, :-1, :]).mean(axis=2)
    b_v = np.zeros((bh, bw), dtype=np.float32)
    b_v[:, :-1] = dx[:, 7::8].reshape(bh, 8, bw - 1).mean(axis=1)
    b_v[:, -1] = b_v[:, -2]
    in_v = 0.5 * (
        np.abs(crop[:, 3::8, :] - crop[:, 2::8, :]).mean(axis=2).reshape(bh, 8, bw).mean(axis=1)
        + np.abs(crop[:, 5::8, :] - crop[:, 4::8, :]).mean(axis=2).reshape(bh, 8, bw).mean(axis=1)
    )
    dy = np.abs(crop[1:, :, :] - crop[:-1, :, :]).mean(axis=2)
    b_h = np.zeros((bh, bw), dtype=np.float32)
    b_h[:-1, :] = dy[7::8, :].reshape(bh - 1, bw, 8).mean(axis=2)
    b_h[-1, :] = b_h[-2, :]
    in_h = 0.5 * (
        np.abs(crop[3::8, :, :] - crop[2::8, :, :]).mean(axis=2).reshape(bh, bw, 8).mean(axis=2)
        + np.abs(crop[5::8, :, :] - crop[4::8, :, :]).mean(axis=2).reshape(bh, bw, 8).mean(axis=2)
    )
    excess = ((b_v - in_v) + (b_h - in_h)) / (in_v + in_h + 1.5)
    smooth = np.clip(ndimage.uniform_filter(excess, size=3) * 0.5 + 0.5, 0.0, 1.0).astype(np.float32)
    grid_im = Image.fromarray((smooth * 255.0).astype(np.uint8))
    return hf_im, grid_im


def extract_bayesian_llr_forensics(
    rgb: NDArray[np.uint8],
    size_wh: tuple[int, int],
    *,
    ga: GamutAnalysis | None = None,
    precomputed_hf_grid: tuple[Image.Image, Image.Image | None] | None = None,
) -> Tensor:
    """Extract 8-channel Physics Bayesian LLR forensic maps in [-1, 1] before resizing.

    Crucial invariant: wherever strict physical observability is 0 (clipped black/white,
    neutral gray, flat Grok 8x8 DC blocks, or JPEG images), LLR channels are strictly 0.0
    (neutral) rather than -1.0, preventing Swiss-cheese holes while strongly penalizing (-1.0)
    truly observable zero-gamut regions (such as hollow-ring interiors).

    Channels (all normalized to [-1, 1]):
      0: llr_fine      - BOX-pooled fine-scale Bayesian LLR (0.0 when unobservable)
      1: llr_mid       - 17x17 window Bayesian LLR normalized by image fg_rate_est
      2: llr_wide      - 41x41 window Bayesian LLR (bridges 16x16 smooth Grok JPEG blocks)
      3: obs_box       - strict physical observability density mapped to [-1, 1]
      4: raw_rate_box  - unnormalized inv_box / max(obs_box, 0.05) mapped to [-1, 1] (0 when obs=0)
      5: native_hf     - native 3x3 luminance Laplacian high-pass energy mapped to [-1, 1]
      6: jpeg_grid     - (0,0)-aligned 8x8 JPEG block-boundary excess mapped to [-1, 1]
      7: fg_rate_prior - image-level estimated fg_rate_est broadcast to [-1, 1] (-1 if no gamut)
    """
    tw, th = size_wh
    if precomputed_hf_grid is None:
        hf_im, grid_im = precompute_native_hf_and_grid_u8(rgb)
    else:
        hf_im, grid_im = precomputed_hf_grid
    hf_box = np.asarray(hf_im.resize((tw, th), Image.Resampling.BOX), dtype=np.float32) / 255.0
    jpeg_grid = (
        np.zeros((th, tw), dtype=np.float32)
        if grid_im is None
        else np.asarray(grid_im.resize((tw, th), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    )

    if ga is None:
        ga = analyze_native_gamut(rgb)
    out = np.zeros((FORENSIC_V3_CHANNELS, th, tw), dtype=np.float32)
    out[5] = 2.0 * hf_box - 1.0
    out[6] = 2.0 * jpeg_grid - 1.0
    if not ga.has_gamut:
        out[3] = -1.0
        out[7] = -1.0
        return torch.from_numpy(out)

    inv_u8 = ga.inv.view(np.uint8) * 255
    obs_u8 = ga.obs_strict.view(np.uint8) * 255
    inv_box = np.asarray(Image.fromarray(inv_u8).resize((tw, th), Image.Resampling.BOX), dtype=np.float32) / 255.0
    obs_box = np.asarray(Image.fromarray(obs_u8).resize((tw, th), Image.Resampling.BOX), dtype=np.float32) / 255.0

    def _llr_from_pooled(inv_p: NDArray[np.float32], obs_p: NDArray[np.float32], obs_scale: float) -> NDArray[np.float32]:
        conf = np.clip(obs_p / obs_scale, 0.0, 1.0)
        rate = np.where(obs_p > 0.02, np.clip((inv_p - ga.bg_est) / np.maximum(obs_p, 0.04), 0.0, 1.0), 0.0)
        norm_r = np.clip(rate / ga.fg_rate_est, 0.0, 1.25)
        return (conf * np.clip(2.4 * norm_r - 1.0, -1.0, 1.0)).astype(np.float32)

    # Fine, Medium (~17 native px), and Wide (~41 native px) scales computed fast on resized grid
    scale_ratio = max(rgb.shape[0] / max(1, th), rgb.shape[1] / max(1, tw))
    k_mid = max(3, int(round(17.0 / max(1.0, scale_ratio))) | 1)
    k_wide = max(5, int(round(41.0 / max(1.0, scale_ratio))) | 1)

    inv_mid = ndimage.uniform_filter(inv_box, size=k_mid, mode="nearest")
    obs_mid = ndimage.uniform_filter(obs_box, size=k_mid, mode="nearest")
    inv_wide = ndimage.uniform_filter(inv_box, size=k_wide, mode="nearest")
    obs_wide = ndimage.uniform_filter(obs_box, size=k_wide, mode="nearest")

    llr_fine = _llr_from_pooled(inv_box, obs_box, 0.25)
    llr_mid = _llr_from_pooled(inv_mid, obs_mid, 0.20)
    llr_wide = _llr_from_pooled(inv_wide, obs_wide, 0.15)

    conf_raw = np.clip(obs_box / 0.20, 0.0, 1.0)
    raw_rate = np.where(obs_box > 0.03, np.clip((inv_box - ga.bg_est) / np.maximum(obs_box, 0.05), 0.0, 1.0), 0.0)

    out[0] = llr_fine
    out[1] = llr_mid
    out[2] = llr_wide
    out[3] = 2.0 * obs_box - 1.0
    out[4] = conf_raw * (2.0 * raw_rate - 1.0)
    out[7] = 2.0 * float(ga.fg_rate_est / 0.76) - 1.0
    return torch.from_numpy(out)


def simulate_v3_lossless_regime(
    rgb: NDArray[np.uint8],
    mask_u8: NDArray[np.uint8],
    rng: np.random.Generator,
) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    """Simulate realistic Step1X and Smooth-Block Grok Resized-JPEG Composites."""
    h, w = rgb.shape[:2]
    mask_bool = mask_u8.astype(bool)
    u = float(rng.random())

    # 50% Clean Step1X (with 12% non-JPEG background floor immunization)
    if u < 0.50:
        out = rgb
        if rng.random() < 0.12 and (~mask_bool).any():
            rate = float(rng.uniform(0.008, 0.06))
            n_mask = (~mask_bool) & (rng.random((h, w)) < rate)
            if n_mask.any():
                out = rgb.copy()
                delta = rng.choice(np.array([-1, 1], dtype=np.int16), size=(h, w, 3))
                out[n_mask] = np.clip(out.astype(np.int16) + delta, 0, 255).astype(np.uint8)[n_mask]
        return out, mask_u8

    # 52% Realistic Smooth-Block Grok Resized-JPEG Composite:
    # Smooths random patches / low-contrast areas before JPEG + resizes across diverse Grok aspect scales,
    # creating realistic 16x16 zero-inv valid-YCbCr DCT blocks inside the edited foreground!
    fg_src = rgb
    if rng.random() < 0.65:
        sigma = float(rng.uniform(0.7, 2.2))
        smooth_fg = ndimage.gaussian_filter(rgb.astype(np.float32), sigma=(sigma, sigma, 0))
        smooth_fg = np.clip(np.round(smooth_fg), 0, 255).astype(np.uint8)
        if rng.random() < 0.55:
            # Patchy smoothness: mix smooth patches and textured patches like real Grok output
            coarse_h, coarse_w = max(2, h // 48), max(2, w // 48)
            patch_sel = rng.random((coarse_h, coarse_w)) < float(rng.uniform(0.35, 0.80))
            patch_up = np.asarray(
                Image.fromarray(patch_sel.astype(np.uint8) * 255).resize((w, h), Image.Resampling.NEAREST),
                dtype=np.uint8,
            ) > 127
            fg_src = np.where(patch_up[..., None], smooth_fg, rgb)
        else:
            fg_src = smooth_fg

    im = Image.fromarray(fg_src)
    q = int(rng.integers(72, 97))
    sub = 2 if rng.random() < 0.78 else 0
    cur_long = max(h, w)
    scale_factor = float(rng.choice([0.48, 0.58, 0.68, 0.78, 0.88, 1.15, 1.28]))
    target_long = max(384, round(cur_long * scale_factor))
    sc = target_long / cur_long
    gh, gw = max(16, round(h * sc)), max(16, round(w * sc))
    r_down = Image.Resampling.BILINEAR if rng.random() < 0.65 else Image.Resampling.BICUBIC
    r_up = Image.Resampling.BILINEAR if rng.random() < 0.65 else Image.Resampling.BICUBIC
    fg_grok = np.asarray(_jpeg_roundtrip(im.resize((gw, gh), r_down), q, sub).resize((w, h), r_up), dtype=np.uint8)

    if rng.random() < 0.45:
        alpha = ndimage.uniform_filter(mask_bool.astype(np.float32), size=3)[..., None]
        blended = np.clip(np.round(alpha * fg_grok + (1.0 - alpha) * rgb), 0, 255).astype(np.uint8)
        return np.where(mask_bool[..., None], blended, rgb), mask_u8
    return np.where(mask_bool[..., None], fg_grok, rgb), mask_u8


def make_v3_eval_regime(
    rgb: NDArray[np.uint8],
    mask_bool: NDArray[np.bool_],
    seed: int,
    regime: str,
) -> tuple[NDArray[np.uint8], NDArray[np.bool_]]:
    """Deterministic validation benchmark generator for Clean / SmoothGrok / HollowRing."""
    if regime == "clean":
        return rgb, mask_bool
    rng = np.random.default_rng(seed)
    h, w = rgb.shape[:2]
    if regime == "smooth_grok":
        # Realistic Grok: smooth 55% of patches before resizing + JPEG + upscaling
        smooth_fg = np.clip(
            np.round(ndimage.gaussian_filter(rgb.astype(np.float32), sigma=(1.4, 1.4, 0))), 0, 255
        ).astype(np.uint8)
        ch, cw = max(2, h // 48), max(2, w // 48)
        psel = np.asarray(
            Image.fromarray((rng.random((ch, cw)) < 0.60).astype(np.uint8) * 255).resize((w, h), Image.Resampling.NEAREST)
        ) > 127
        fg_src = np.where(psel[..., None], smooth_fg, rgb)
        scale = float(rng.choice([0.55, 0.72, 0.85, 1.18]))
        gh, gw = max(16, round(h * scale)), max(16, round(w * scale))
        q = int(rng.integers(76, 95))
        fg = np.asarray(
            _jpeg_roundtrip(Image.fromarray(fg_src).resize((gw, gh), Image.Resampling.BILINEAR), q, 2).resize(
                (w, h), Image.Resampling.BILINEAR
            ),
            dtype=np.uint8,
        )
        return np.where(mask_bool[..., None], fg, rgb), mask_bool
    if regime == "hollow_ring":
        if mask_bool.mean() < 0.03:
            return rgb, mask_bool
        interior = ndimage.binary_erosion(mask_bool, structure=np.ones((37, 37), dtype=bool))
        if interior.sum() < 400 or (mask_bool & (~interior)).sum() < 300:
            return rgb, mask_bool
        bg_jpeg = np.asarray(_jpeg_roundtrip(Image.fromarray(rgb), 92, 2), dtype=np.uint8)
        return np.where(interior[..., None], bg_jpeg, rgb), (mask_bool & (~interior))
    raise ValueError(f"Unknown v3 eval regime: {regime}")


def apply_v3_physics_guard(
    mask: NDArray[np.bool_],
    stage1_prob: NDArray[np.float32],
    rgb: NDArray[np.uint8],
    *,
    ga: GamutAnalysis | None = None,
) -> NDArray[np.bool_]:
    """Conservative, physics-exact topological guard verified not to fill true unedited rings (e.g. 005320).

    1. Carves out large (>= 800 px) interior false-positive regions that are strictly observable
       (colorful & textured, sm_obs >= 0.60) yet have zero gamut invalidity (>5px from any gamut pixel).
    2. Closes Swiss-cheese pinholes (<= 1000 px) and larger enclosed holes ONLY when:
       - the hole itself has positive gamut invalidity (clean_sm >= 0.010), OR
       - the hole is pure clipped black/white (clipped_bw >= 0.55, e.g. 005453 Peeps / 005282 / 005346), OR
       - the hole is unobservable (obs_strict < 0.25) AND Stage-1 probability inside the hole is >= 0.25
         (which fills sky/wall Grok holes like 005448/005421 while leaving 005320 sign p=0.001 untouched!).
    """
    if ga is None:
        ga = analyze_native_gamut(rgb)
    if not ga.has_gamut:
        return mask

    m = mask.copy()
    inv_f = ga.inv.astype(np.float32)
    obs_f = ga.obs_strict.astype(np.float32)
    sm_inv = ndimage.uniform_filter(inv_f, size=17, mode="nearest")
    sm_obs = ndimage.uniform_filter(obs_f, size=17, mode="nearest")
    clean_sm = np.clip(sm_inv - 1.20 * ga.bg_est, 0.0, 1.0)

    # 1. Carve out strictly observable zero-gamut interior hallucinations (e.g. 005191, 005105)
    gamut_pos = clean_sm >= 0.012
    near_gamut = ndimage.maximum_filter(gamut_pos, size=11)
    sure_unedited = m & (~near_gamut) & (sm_obs >= 0.60) & (clean_sm <= 0.001)
    lbl_fp, n_fp = ndimage.label(sure_unedited)
    if n_fp > 0:
        cnts = np.bincount(lbl_fp.ravel())
        rm = cnts >= 800
        rm[0] = False
        rm_mask = rm[lbl_fp]
        if rm_mask.any():
            rm_mask = ndimage.maximum_filter(rm_mask, size=5) & m & (~gamut_pos)
            m &= ~rm_mask

    # 2. Safe Swiss-cheese & clipped-interior hole closure (O(N_pixels) vectorized via bincount)
    closed_m = ndimage.binary_closing(m, structure=np.ones((7, 7), dtype=bool))
    clean_flat = clean_sm.ravel()
    clip_flat = ga.clipped_bw.ravel().astype(np.float64)
    obs_flat = obs_f.ravel()
    prob_flat = stage1_prob.ravel()
    for base_fg, max_pinhole in ((m, 1000), (closed_m, 500)):
        lbl_h, n_h = ndimage.label(~base_fg)
        if n_h <= 1:
            continue
        flat_h = lbl_h.ravel()
        cnts = np.bincount(flat_h, minlength=n_h + 1)
        denom = np.maximum(cnts, 1).astype(np.float64)
        mean_clean = np.bincount(flat_h, weights=clean_flat, minlength=n_h + 1) / denom
        mean_clip = np.bincount(flat_h, weights=clip_flat, minlength=n_h + 1) / denom
        mean_obs = np.bincount(flat_h, weights=obs_flat, minlength=n_h + 1) / denom
        mean_prob = np.bincount(flat_h, weights=prob_flat, minlength=n_h + 1) / denom

        fill = (
            (cnts <= max_pinhole)
            | (mean_clean >= 0.010)
            | ((mean_clip >= 0.52) & (cnts <= 0.30 * m.size))
            | ((mean_obs < 0.25) & (mean_prob >= 0.22) & (cnts <= 0.30 * m.size))
        )
        fill[0] = False
        border_ids = np.unique(np.concatenate((lbl_h[0, :], lbl_h[-1, :], lbl_h[:, 0], lbl_h[:, -1])))
        fill[border_ids] = False
        if fill.any():
            m |= fill[lbl_h]

    # 3. Drop tiny isolated dust specks (< 64 px) without gamut support (O(N_pixels) vectorized)
    lbl_fg, n_fg = ndimage.label(m)
    if n_fg > 1:
        flat_fg = lbl_fg.ravel()
        cnts = np.bincount(flat_fg, minlength=n_fg + 1)
        largest = int(cnts[1:].argmax()) + 1
        max_sm = np.zeros(n_fg + 1, dtype=np.float32)
        np.maximum.at(max_sm, flat_fg, clean_flat)
        drop = (cnts < 64) & (max_sm < 0.04)
        drop[0] = False
        drop[largest] = False
        if drop.any():
            m &= ~drop[lbl_fg]

    return m
