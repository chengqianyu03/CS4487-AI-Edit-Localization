import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image
from scipy import ndimage
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from localization.data import YCBCR_VALID_LUT, SegmentationDataset, decode_rle, encode_rle, read_records, split_records
from localization.training import _raw_scale_probability, apply_forensic_hole_closure, binary_metrics
from validate_small_base import ROOT, RUNS, SCALES, SMALL, SNAP, SPLITS, THRESHOLD, load_ema, shared_records


OFFSETS = np.array([(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)])
SEED, FIT_IMAGES, PIXELS_PER_IMAGE, EPOCHS = 4487, 320, 1536, 12
BOX_SMALL = "adn_dinov2_s_s784_box_f0_ema"
V1_TRIAL = RUNS / "small_boundary_trial_v1"
BOX_TRIAL = RUNS / "small_boundary_trial_box_f0"


def boundary_indices(prior):
    foreground = prior >= THRESHOLD
    near = ndimage.maximum_filter(foreground, size=5, mode="nearest") != ndimage.minimum_filter(foreground, size=5, mode="nearest")
    return np.flatnonzero(near & (prior > 0.15) & (prior < 0.85))


def native_features(rgb, raw, prior, indices):
    height, width = prior.shape
    rows, cols = np.unravel_index(indices, prior.shape)
    center = rgb[rows, cols]
    native = center.astype(np.float32) / 255.0
    features = [raw[rows, cols], prior[rows, cols], ~YCBCR_VALID_LUT[tuple(center.T)],
                ((center > 0) & (center < 255)).all(axis=1), *native.T]
    for radius in (1, 3):
        near_rows = np.clip(rows[:, None] + radius * OFFSETS[:, 0], 0, height - 1)
        near_cols = np.clip(cols[:, None] + radius * OFFSETS[:, 1], 0, width - 1)
        neighbor = rgb[near_rows, near_cols]
        confidence = raw[near_rows, near_cols]
        invalid = ~YCBCR_VALID_LUT[neighbor[..., 0], neighbor[..., 1], neighbor[..., 2]]
        distance = np.abs(neighbor.astype(np.float32) / 255.0 - native[:, None, :]).mean(axis=2)
        similarity = 1.0 / (1.0 + (24.0 * distance) ** 2)
        weight = similarity / similarity.sum(axis=1, keepdims=True)
        features.extend([confidence.mean(axis=1), invalid.mean(axis=1), (weight * confidence).sum(axis=1),
                         (weight * invalid).sum(axis=1), np.where(confidence >= THRESHOLD, distance, 1.0).min(axis=1),
                         np.where(confidence < THRESHOLD, distance, 1.0).min(axis=1), distance.mean(axis=1)])
    return np.stack(features, axis=1).astype(np.float32)


class BoundaryResidual(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(21, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, features):
        anchor = torch.logit(features[:, 1], eps=1e-5)
        return anchor + 2.0 * self.layers(features).squeeze(1).tanh()


def select_records(smoke, box=False):
    splits = [json.loads((RUNS / name / "split.json").read_text(encoding="utf-8")) for name in SPLITS[:2]]
    fit_pool = set.intersection(*(set(split["train"]) for split in splits))
    held = set.intersection(*(set(split["validation"]) for split in splits))
    previous = json.loads((RUNS / "small_edge_snap_holdout_s672_784.json").read_text(encoding="utf-8"))
    reference = {row["id"]: row["small"]["iou"] for row in previous["rows"]}
    if (fit_pool & held or not set(reference) <= held or previous["count"] != len(reference)
            or previous["threshold"] != THRESHOLD or previous["edge_snap"] != SNAP
            or tuple(previous["tta_scales"]) != SCALES or not previous["flip"]):
        raise ValueError("Unexpected data split or baseline recipe")
    records = {record.image_id: record for record in read_records(ROOT / "dataset", "train")}
    fit_ids = np.random.default_rng(SEED).choice(sorted(fit_pool), FIT_IMAGES, replace=False).tolist()
    check_ids = list(reference)
    if box:
        box_train, box_val = split_records(list(records.values()), 0.1, SEED, fold=0)
        train_ids = {item.image_id for item in box_train}
        val_ids = {item.image_id for item in box_val}
        champion = json.loads((V1_TRIAL / "report.json").read_text(encoding="utf-8"))
        if (train_ids != set(splits[1]["train"]) or val_ids != set(splits[1]["validation"])
                or fit_ids != champion["fit_ids"] or check_ids != [row["id"] for row in champion["rows"]]
                or not set(fit_ids) <= train_ids or not set(check_ids) <= val_ids):
            raise ValueError("Reconstructed BOX fold or paired trial IDs differ from the incumbent")
    if smoke:
        fit_ids, check_ids = fit_ids[:6], check_ids[:6]
    return [records[key] for key in fit_ids], [records[key] for key in check_ids], reference


@torch.inference_mode()
def predict_prior(model, batches, record, device):
    total = None
    for size, batch in zip(SCALES, batches):
        model.image_size = size
        scale = _raw_scale_probability(model, batch, record, device, "bf16", True)
        total = scale if total is None else total + scale
    raw = total / len(SCALES)
    prior = apply_forensic_hole_closure(raw, record, THRESHOLD, edge_snap=SNAP)
    return raw.cpu().numpy(), prior.cpu().numpy()


def native_samples(records, model, device, label):
    loaders = [DataLoader(SegmentationDataset(records, size, False, SEED), batch_size=1, num_workers=0) for size in SCALES]
    for record, batches in tqdm(zip(records, zip(*loaders)), total=len(records), desc=label):
        raw, prior = predict_prior(model, batches, record, device)
        with Image.open(record.path) as source:
            rgb = np.asarray(source.convert("RGB"))
        yield record, rgb, raw, prior, boundary_indices(prior)


def pixel_quotas(capacities, budget, rng):
    caps = np.asarray(capacities, dtype=np.int64)
    if not caps.size or np.any(caps < 1) or not caps.size <= budget <= int(caps.sum()):
        raise ValueError("Insufficient distinct boundary pixels for the fixed coverage budget")
    low, high = 1, int(caps.max())
    while low < high:
        level = (low + high + 1) // 2
        if np.minimum(caps, level).sum() <= budget:
            low = level
        else:
            high = level - 1
    quotas = np.minimum(caps, low)
    remainder = int(budget - quotas.sum())
    if remainder:
        quotas[rng.choice(np.flatnonzero(caps > quotas), remainder, replace=False)] += 1
    return quotas


def fit_head(head, model, records, device, *, pixel_budget=None, image_goal=None):
    rng = np.random.default_rng(SEED)
    samples, targets, used_ids = [], [], []

    def stream():
        consumed = 0
        while consumed < len(records):
            needed = image_goal - len(used_ids) if image_goal is not None else len(records)
            group = records[consumed:consumed + needed]
            if not group:
                break
            yield from native_samples(group, model, device, "[fit: frozen Small]")
            consumed += len(group)

    for record, rgb, raw, prior, indices in stream():
        if not len(indices):
            continue
        if len(indices) > PIXELS_PER_IMAGE:
            indices = rng.choice(indices, PIXELS_PER_IMAGE, replace=False)
        truth = decode_rle(record.annotation, record.height, record.width).astype(bool)
        samples.append(native_features(rgb, raw, prior, indices))
        targets.append(truth.ravel()[indices].astype(np.float32))
        used_ids.append(record.image_id)
    if not samples:
        raise ValueError("No uncertain training boundary pixels")
    if image_goal is not None and len(used_ids) != image_goal:
        raise ValueError("Not enough distinct training images with uncertain boundaries")
    if pixel_budget is not None:
        quotas = pixel_quotas([len(part) for part in samples], pixel_budget, rng)
        for index, quota in enumerate(quotas):
            if quota < len(samples[index]):
                chosen = rng.choice(len(samples[index]), int(quota), replace=False)
                samples[index] = samples[index][chosen]
                targets[index] = targets[index][chosen]
    weights = [np.full(len(part), 1.0 / len(part), dtype=np.float32) for part in samples]
    features, labels, importance = [torch.from_numpy(np.concatenate(parts)).to(device) for parts in (samples, targets, weights)]
    importance = importance / importance.mean()
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.002, weight_decay=0.001)
    anchor = torch.logit(features[:, 1], eps=1e-5)
    steps = 0
    for _ in range(EPOCHS):
        for batch in torch.randperm(len(features), device=device).split(4096):
            prediction = head(features[batch])
            loss = F.binary_cross_entropy_with_logits(prediction, labels[batch], reduction="none")
            loss = ((loss + 0.01 * (prediction - anchor[batch]).square()) * importance[batch]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            steps += 1
    head.eval()
    stats = {"images_with_candidates": len(samples), "sampled_pixels": len(features), "optimizer_steps": steps}
    if pixel_budget is not None:
        stats.update(fit_ids=used_ids, min_quota=int(quotas.min()), max_quota=int(quotas.max()))
    return stats


@torch.inference_mode()
def refined_probability(head, rgb, raw, prior, indices, device):
    corrected = prior.copy(order="C")
    for start in range(0, len(indices), 8192):
        part = indices[start:start + 8192]
        features = torch.from_numpy(native_features(rgb, raw, prior, part)).to(device)
        corrected.ravel()[part] = head(features).sigmoid().cpu().numpy()
    return corrected


def refined_mask(head, rgb, raw, prior, indices, device):
    return refined_probability(head, rgb, raw, prior, indices, device) >= THRESHOLD


@torch.inference_mode()
def evaluate_head(head, model, records, reference, device, *, incumbent_head=None):
    rows = []
    for record, rgb, raw, prior, indices in native_samples(records, model, device, "[paired: boundary head]"):
        truth = decode_rle(record.annotation, record.height, record.width).astype(bool)
        baseline = prior >= THRESHOLD
        corrected = refined_mask(head, rgb, raw, prior, indices, device)
        changed = corrected != baseline
        row = {"id": record.image_id, "candidates": len(indices), "fixed": int((changed & (corrected == truth)).sum()),
               "broken": int((changed & (corrected != truth)).sum())}
        masks = [("baseline", baseline), ("refined", corrected)]
        if incumbent_head is not None:
            masks.append(("incumbent", refined_mask(incumbent_head, rgb, raw, prior, indices, device)))
        for label, mask in masks:
            iou, recall = binary_metrics(int((mask & truth).sum()), int(mask.sum()), int(truth.sum()))
            row[label] = {"iou": iou, "recall": recall}
        if reference is not None and abs(row["baseline"]["iou"] - reference[record.image_id]) > 1e-5:
            raise ValueError(f"Baseline reproduction failed on {record.image_id}")
        rows.append(row)
    return rows


@torch.inference_mode()
def load_frozen(device, box=False, *, trial_dir=None):
    small_run = BOX_SMALL if box else SMALL
    directory = trial_dir if trial_dir is not None else (BOX_TRIAL if box else V1_TRIAL)
    saved = torch.load(directory / "head.pt", map_location="cpu", weights_only=True)
    if (saved["small_run"] != small_run or tuple(saved["scales"]) != SCALES or saved["flip"] is not True
            or saved["threshold"] != THRESHOLD or saved["edge_snap"] != SNAP):
        raise ValueError("Boundary head inference settings do not match the frozen trial")
    model, epoch = load_ema(small_run, device)
    if epoch != saved["small_epoch"]:
        raise ValueError("Small EMA epoch does not match the boundary head")
    head = BoundaryResidual().to(device).eval()
    head.load_state_dict(saved["head"], strict=True)
    return model, head


@torch.inference_mode()
def export_frozen(records, destination, device, box=False, *, trial_dir=None):
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite {destination}")
    model, head = load_frozen(device, box, trial_dir=trial_dir)
    rows = []
    for record, rgb, raw, prior, indices in native_samples(records, model, device, "[export: frozen boundary head]"):
        mask = refined_mask(head, rgb, raw, prior, indices, device)
        if mask.shape != (record.height, record.width):
            raise ValueError(f"Unexpected mask dimensions for {record.image_id}")
        rows.append((record.image_id, encode_rle(mask, "column")))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("ID", "Predicted"))
        writer.writerows(rows)
    print(f"Saved {len(rows)} frozen Small boundary predictions to {destination}", flush=True)


def compare_incumbent(rows, previous_rows=None):
    if previous_rows is None:
        previous_rows = json.loads((V1_TRIAL / "report.json").read_text(encoding="utf-8"))["rows"]
    champion = {row["id"]: row["refined"] for row in previous_rows}
    for row in rows:
        row["incumbent"] = champion[row["id"]]
    return paired_head_metrics(rows)


def paired_head_metrics(rows):
    delta = np.array([row["refined"]["iou"] - row["incumbent"]["iou"] for row in rows])
    recall = np.array([row["refined"]["recall"] - row["incumbent"]["recall"] for row in rows])
    paired = np.random.default_rng(SEED).choice(delta, size=(5000, len(rows))).mean(axis=1)
    return {"incumbent_means": {metric: float(np.mean([row["incumbent"][metric] for row in rows])) for metric in ("iou", "recall")},
            "delta_miou": float(delta.mean()), "delta_recall": float(recall.mean()),
            "ci95": np.quantile(paired, [0.025, 0.975]).tolist(),
            "wins_ties_losses": [int((delta > 0).sum()), int((delta == 0).sum()), int((delta < 0).sum())],
            "without_top_five": float(np.sort(delta)[:-5].mean()) if len(delta) > 5 else None}


def confirm_box(limit=None):
    output = BOX_TRIAL / "confirmation.json"
    if limit is None and output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    records = shared_records()
    ids = {record.image_id for record in records}
    for directory in (V1_TRIAL, BOX_TRIAL):
        trial = json.loads((directory / "report.json").read_text(encoding="utf-8"))
        if ids.intersection(trial["fit_ids"]) or ids.intersection(row["id"] for row in trial["rows"]):
            raise ValueError("Confirmation overlaps head fitting or the first evaluation")
    previous = json.loads((RUNS / "paired_small_base_s672_784.json").read_text(encoding="utf-8"))
    reference = {row["id"]: row["small"]["iou"] for row in previous["rows"]}
    if set(reference) != ids or len(records) != len(ids):
        raise ValueError("Unexpected confirmation ID set")
    device = torch.device("cuda")
    started = perf_counter()
    incumbent_model, incumbent_head = load_frozen(device)
    incumbent = evaluate_head(incumbent_head, incumbent_model, records[:limit], reference, device)
    del incumbent_model, incumbent_head
    model, head = load_frozen(device, box=True)
    rows = evaluate_head(head, model, records[:limit], None, device)
    summary = {"count": len(rows), **compare_incumbent(rows, incumbent), "seconds": perf_counter() - started}
    print(json.dumps(summary, indent=2), flush=True)
    if limit is None:
        with output.open("x", encoding="utf-8") as stream:
            json.dump({**summary, "rows": rows}, stream, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Frozen Small + native boundary residual pilot.")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--smoke", action="store_true", help="Test on six fit and six validation images without saving.")
    modes.add_argument("--predict-csv", type=Path, help="Export test masks from the frozen trial without fitting.")
    modes.add_argument("--confirm-box", action="store_true", help="Compare both frozen boundary heads on the remaining Small holdout.")
    parser.add_argument("--box", action="store_true", help="Use frozen BOX Small and its own separately fitted boundary head.")
    parser.add_argument("--predict-data", type=Path, help="Dataset root for --predict-csv (default: project dataset).")
    args = parser.parse_args()
    if args.predict_data is not None and args.predict_csv is None:
        parser.error("--predict-data requires --predict-csv")
    if args.confirm_box:
        confirm_box()
        return
    if args.predict_csv is not None:
        export_frozen(read_records(args.predict_data or ROOT / "dataset", "test"), args.predict_csv, torch.device("cuda"), args.box)
        return
    started = perf_counter()
    output = BOX_TRIAL if args.box else V1_TRIAL
    small_run = BOX_SMALL if args.box else SMALL
    if not args.smoke and output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite previous trial: {output}")
    device = torch.device("cuda")
    torch.manual_seed(SEED)
    fit, held, reference = select_records(args.smoke, args.box)
    model, epoch = load_ema(small_run, device)
    model.requires_grad_(False)
    head = BoundaryResidual().to(device)
    fit_start = perf_counter()
    stats = fit_head(head, model, fit, device)
    torch.cuda.synchronize()
    eval_start = perf_counter()
    rows = evaluate_head(head, model, held, None if args.box else reference, device)
    finished = perf_counter()
    means = {label: {key: float(np.mean([row[label][key] for row in rows])) for key in ("iou", "recall")}
             for label in ("baseline", "refined")}
    deltas = np.array([row["refined"]["iou"] - row["baseline"]["iou"] for row in rows])
    bootstrap = np.random.default_rng(SEED).choice(deltas, size=(5000, len(rows))).mean(axis=1)
    interval = np.quantile(bootstrap, [0.025, 0.975]).tolist()
    summary = {"n_fit": len(fit), "n_validation": len(rows), **stats, "means": means,
               "delta_miou": float(deltas.mean()), "ci95": interval,
               "wins_ties_losses": [int((deltas > 0).sum()), int((deltas == 0).sum()), int((deltas < 0).sum())],
               "fixed_pixels": sum(row["fixed"] for row in rows), "broken_pixels": sum(row["broken"] for row in rows),
               "max_abs_baseline_drift": None if args.box else max(abs(row["baseline"]["iou"] - reference[row["id"]]) for row in rows),
               "fit_seconds": eval_start - fit_start, "validation_seconds": finished - eval_start,
               "total_seconds": finished - started}
    if args.box:
        summary["vs_champion"] = compare_incumbent(rows)
    print(json.dumps(summary, indent=2), flush=True)
    if not args.smoke:
        output.mkdir(parents=True, exist_ok=True)
        torch.save({"head": {key: value.cpu() for key, value in head.state_dict().items()}, "small_run": small_run,
                    "small_epoch": epoch, "scales": SCALES, "flip": True, "threshold": THRESHOLD, "edge_snap": SNAP}, output / "head.pt")
        report = {**summary, "small_run": small_run, "small_epoch": epoch, "seed": SEED, "epochs": EPOCHS, "fit_ids": [item.image_id for item in fit], "rows": rows}
        (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved trial weights and report to {output}", flush=True)


if __name__ == "__main__":
    main()