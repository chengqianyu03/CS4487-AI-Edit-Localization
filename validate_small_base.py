import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage
from torch.utils.data import DataLoader
from tqdm import tqdm

from localization.data import SegmentationDataset, decode_rle, read_records
from localization.models import build_model
from localization.training import _raw_scale_probability, apply_forensic_hole_closure, binary_metrics


ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
SMALL = "adn_dinov2_s_s784_aug-light_r8_ema"
BASE = "adn_clean_b_s784_box_f1_ema"
SPLITS = ("adn_dinov2_s_s448_aug-light_r8_ema", SMALL, "adn_clean_b_s448_box_f1_ema", BASE)
SCALES = (672, 784)
THRESHOLD, SNAP, BASE_SHARE = 0.50, 0.15, 0.45
AUDIT_THRESHOLD = 0.42


def shared_records(edge_snap_holdout=False):
    holdouts = []
    for name in (SPLITS[:2] if edge_snap_holdout else SPLITS):
        split = json.loads((RUNS / name / "split.json").read_text(encoding="utf-8"))
        held = set(split["validation"])
        if held.intersection(split["train"]):
            raise ValueError(f"Train/validation overlap in {name}")
        holdouts.append(held)
    shared = set.intersection(*holdouts)
    if edge_snap_holdout:
        audit = json.loads((RUNS / "small_error_audit_s672_784.json").read_text(encoding="utf-8"))
        used = {row["id"] for row in audit["rows"]}
        if len(used) != audit["count"] or not used.issubset(shared):
            raise ValueError("Prior audit IDs do not match the Small holdout")
        shared -= used
    records = [record for record in read_records(ROOT / "dataset", "train") if record.image_id in shared]
    if len(records) != len(shared) or not records:
        raise ValueError("Shared validation IDs do not match the training manifest")
    return records


def load_ema(name, device):
    saved = torch.load(RUNS / name / "best.pt", map_location="cpu", weights_only=True)
    if not saved["eval_ema"]:
        raise ValueError(f"Expected an EMA checkpoint for {name}")
    model = build_model(**saved["config"], pretrained=True)
    model.load_trainable_state(saved["ema"]["shadow"])
    return model.to(device).eval(), int(saved["epoch"])


def zero_overlap_pixels(region, other):
    components, count = ndimage.label(region)
    sizes = np.bincount(components.ravel(), minlength=count + 1)[1:]
    hits = np.bincount(components[other], minlength=count + 1)[1:]
    return int(sizes[hits == 0].sum())


def error_geometry(mask, truth):
    missed = truth & ~mask
    extra = mask & ~truth
    inner = ndimage.minimum_filter(truth, size=5, mode="nearest")
    outer = ndimage.maximum_filter(truth, size=5, mode="nearest")
    return {"union": int((mask | truth).sum()), "fn": int(missed.sum()), "fp": int(extra.sum()),
            "fn_near": int((missed & ~inner).sum()), "fp_near": int((extra & outer).sum()),
            "fn_whole": zero_overlap_pixels(truth, mask), "fp_whole": zero_overlap_pixels(mask, truth)}


@torch.inference_mode()
def evaluate_pairs(records, audit_small=False, edge_snap_ablation=False):
    device = torch.device("cuda")
    names = (SMALL,) if audit_small or edge_snap_ablation else (SMALL, BASE)
    checkpoints = {name: load_ema(name, device) for name in names}
    loaders = [DataLoader(SegmentationDataset(records, size, False, 4487), batch_size=1, num_workers=0) for size in SCALES]
    rows = []
    for record, batches in tqdm(zip(records, zip(*loaders)), total=len(records), desc="[paired validation]"):
        probabilities = []
        for model, _ in checkpoints.values():
            total = None
            for size, batch in zip(SCALES, batches):
                model.image_size = size
                prediction = _raw_scale_probability(model, batch, record, device, "bf16", True)
                total = prediction if total is None else total + prediction
            probabilities.append(total / len(SCALES))
        variants = [("small", probabilities[0], THRESHOLD)]
        if audit_small:
            variants.append(("lower", probabilities[0], AUDIT_THRESHOLD))
        elif edge_snap_ablation:
            variants.append(("snap_off", probabilities[0], THRESHOLD))
        else:
            small_prob, base_prob = probabilities
            blend = small_prob * (1.0 - BASE_SHARE) + base_prob * BASE_SHARE
            variants.extend([("base", base_prob, THRESHOLD), ("blend", blend, THRESHOLD)])
        truth = decode_rle(record.annotation, record.height, record.width).astype(bool)
        truth_count = int(truth.sum())
        row = {"id": record.image_id}
        masks = {}
        for label, probability, threshold in variants:
            closed = apply_forensic_hole_closure(probability, record, threshold, edge_snap=0.0 if label == "snap_off" else SNAP)
            mask = (closed >= threshold).cpu().numpy()
            iou, recall = binary_metrics(int((mask & truth).sum()), int(mask.sum()), truth_count)
            row[label] = {"iou": iou, "recall": recall}
            if audit_small and label == "small":
                row["geometry"] = error_geometry(mask, truth)
            if edge_snap_ablation:
                masks[label] = mask
        if edge_snap_ablation:
            changed = masks["small"] != masks["snap_off"]
            fixed = changed & (masks["small"] == truth)
            broken = changed & (masks["small"] != truth)
            near = ndimage.maximum_filter(truth, size=5, mode="nearest") != ndimage.minimum_filter(truth, size=5, mode="nearest")
            row["snap_pixel_changes"] = {"fixed": int(fixed.sum()), "broken": int(broken.sum()),
                                         "fixed_near": int((fixed & near).sum()), "broken_near": int((broken & near).sum())}
        rows.append(row)
    return rows, {name: epoch for name, (_, epoch) in checkpoints.items()}


def summarize(rows, edge_snap_ablation=False):
    names = ("snap_off", "small") if edge_snap_ablation else ("small", "base", "blend")
    scores = {name: {metric: float(np.mean([row[name][metric] for row in rows])) for metric in ("iou", "recall")}
              for name in names}
    delta = np.array([row[names[-1]]["iou"] - row[names[0]]["iou"] for row in rows])
    rng = np.random.default_rng(4487)
    paired_means = rng.choice(delta, size=(5000, len(delta)), replace=True).mean(axis=1)
    delta_key = "snap_on_minus_off_miou" if edge_snap_ablation else "blend_minus_small_miou"
    result = {"means": scores, delta_key: float(delta.mean()),
              "paired_image_bootstrap_95pct": np.quantile(paired_means, [0.025, 0.975]).tolist(),
              "wins_ties_losses": [int((delta > 0).sum()), int((delta == 0).sum()), int((delta < 0).sum())]}
    if edge_snap_ablation:
        result["snap_pixel_changes"] = {key: sum(row["snap_pixel_changes"][key] for row in rows)
                                        for key in rows[0]["snap_pixel_changes"]}
    return result


def summarize_audit(rows, full):
    previous = json.loads((RUNS / "paired_small_base_s672_784.json").read_text(encoding="utf-8"))
    reference = {row["id"]: row["small"]["iou"] for row in previous["rows"]}
    ids = [row["id"] for row in rows]
    if len(set(ids)) != len(ids) or (full and set(ids) != set(reference)):
        raise ValueError("Audit IDs differ from the paired baseline")
    ranked = sorted(rows, key=lambda row: (reference[row["id"]], row["id"]))
    max_drift = max(abs(row["small"]["iou"] - reference[row["id"]]) for row in rows)
    result = {"max_abs_baseline_drift": max_drift}
    for name, group in (("all", rows), ("worst25", ranked[:25]), ("remaining", ranked[25:])):
        if not group:
            continue
        geometry = [row["geometry"] for row in group]
        loss = {key: sum(item[key] / max(1, item["union"]) for item in geometry)
                for key in ("fn", "fp", "fn_near", "fp_near", "fn_whole", "fp_whole")}
        total_loss = loss["fn"] + loss["fp"]
        means = {tag: {metric: float(np.mean([row[tag][metric] for row in group]))
                       for metric in ("iou", "recall")} for tag in ("small", "lower")}
        if not np.isclose(total_loss, len(group) * (1.0 - means["small"]["iou"])):
            raise ValueError("Pixel error attribution does not sum to the baseline IoU loss")
        delta = np.array([row["lower"]["iou"] - row["small"]["iou"] for row in group])
        means_delta = np.random.default_rng(4487).choice(delta, size=(5000, len(delta))).mean(axis=1)
        result[name] = {"count": len(group), "mean": means, "delta_miou": float(delta.mean()),
                        "paired_image_bootstrap_95pct": np.quantile(means_delta, [0.025, 0.975]).tolist(),
                        "wins_ties_losses": [int((delta > 0).sum()), int((delta == 0).sum()), int((delta < 0).sum())],
                        "baseline_loss_share": {key: value / total_loss if total_loss else 0.0 for key, value in loss.items()}}
    return result


def main():
    parser = argparse.ArgumentParser(description="Paired Small v1 / Base / fixed blend on shared held-out IDs.")
    parser.add_argument("--limit", type=int, help="Use only the first N shared IDs for a smoke check.")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--audit-small", action="store_true", help="Attribute Small errors and test one fixed lower threshold.")
    modes.add_argument("--edge-snap-ablation", action="store_true", help="Compare fixed snap on/off outside the previous Small audit.")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    shared = shared_records(args.edge_snap_ablation)
    rows, epochs = evaluate_pairs(shared[:args.limit], args.audit_small, args.edge_snap_ablation)
    summary = summarize_audit(rows, args.limit is None) if args.audit_small else summarize(rows, args.edge_snap_ablation)
    print(json.dumps({"count": len(rows), **summary}, indent=2), flush=True)
    if args.limit is None:
        output = RUNS / ("small_error_audit_s672_784.json" if args.audit_small else "paired_small_base_s672_784.json")
        settings = {"base_weight": BASE_SHARE}
        if args.audit_small:
            settings = {"candidate_threshold": AUDIT_THRESHOLD, "boundary_chebyshev_native_px": 2, "component_connectivity": 4}
        if args.edge_snap_ablation:
            output = RUNS / "small_edge_snap_holdout_s672_784.json"
            settings = {"control_edge_snap": 0.0, "excluded_report": "small_error_audit_s672_784.json", "boundary_chebyshev_native_px": 2}
        payload = {"count": len(rows), "epochs": epochs, "splits": SPLITS[:2] if args.edge_snap_ablation else SPLITS, "tta_scales": SCALES, "flip": True,
                   "threshold": THRESHOLD, "edge_snap": SNAP, **settings, **summary, "rows": rows}
        pending = output.with_suffix(".tmp")
        pending.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        pending.replace(output)
        print(f"Written: {output}")


if __name__ == "__main__":
    main()