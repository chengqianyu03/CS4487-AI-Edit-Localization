import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.special import logit
from torch import nn
from torch.nn import functional as F

import deadline_sam_hybrid as hybrid
from localization.data import YCBCR_VALID_LUT, decode_rle, encode_rle, read_records
from localization.ema import ModelEMA
from localization.models.base import SegmentationModel
from localization.training import binary_metrics
from small_boundary_trial import paired_head_metrics


TRIAL = hybrid.RUNS / "native_contour_context_v1"
FORMAT = "cityu-contour-context-v1"
SEED, FIT, PATCHES, EPOCHS = 96738, 512, 16, 12
CHANNELS, WIDTH, SCALE = 9, 24, 8.5
DILATIONS = (1, 2, 4, 1)
HALO, CORE, TILE = 1 + sum(DILATIONS), 24, 192
PUBLIC = hybrid.ROOT / "submissions" / "native_contour_context_v1_web.csv"


class ContourHead(SegmentationModel):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(CHANNELS, WIDTH, 3, padding=1)
        self.blocks = nn.ModuleList(nn.Sequential(nn.Conv2d(WIDTH, WIDTH, 3, padding=dilation, dilation=dilation),
                                                  nn.SiLU(), nn.Conv2d(WIDTH, WIDTH, 1)) for dilation in DILATIONS)
        self.out = nn.Conv2d(WIDTH, 1, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, values):
        hidden = F.silu(self.stem(values))
        for block in self.blocks:
            hidden = hidden + block(hidden)
        return SCALE * values[:, :1] + 5.0 * self.out(hidden).tanh()


def frozen_parent(device):
    path = hybrid.TRIAL / "fusion.pt"
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if (saved["format"] != hybrid.FORMAT or not saved["approved"] or len(saved["heads"]) != hybrid.FOLDS
            or saved["sources"] != hybrid.input_hashes()):
        raise ValueError("Original approved fusion and all three verified upstream weights are required")
    heads = []
    for state in saved["heads"]:
        head = hybrid.FusionHead(saved["features"]).to(device).eval()
        head.load_trainable_state(state)
        heads.append(head)
    return heads, digest


def native_field(maps, band, heads, device):
    rgb, raw, _, anchor, semantic = maps
    values = np.empty((CHANNELS, *anchor.shape), dtype=np.float32)
    np.clip(anchor, 1e-6, 1.0 - 1e-6, out=values[0])
    logit(values[0], out=values[0])
    for part, scores, _ in hybrid.band_scores(heads, band, maps, device):
        values[0].ravel()[part] = scores
    np.clip(values[0], -SCALE, SCALE, out=values[0])
    values[0] /= SCALE
    values[1] = ~YCBCR_VALID_LUT[rgb[..., 0], rgb[..., 1], rgb[..., 2]]
    values[2] = (rgb.min(axis=2) > 0) & (rgb.max(axis=2) < 255)
    values[3:6] = np.moveaxis(rgb, -1, 0)
    values[3:6] /= 255.0
    values[6], values[7], values[8] = raw, anchor, semantic
    values[1:] *= 2.0
    values[1:] -= 1.0
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite native evidence")
    return values


def native_crop(values, top, left, height, width):
    rows = np.arange(top - HALO, top + height + HALO).clip(0, values.shape[1] - 1)
    cols = np.arange(left - HALO, left + width + HALO).clip(0, values.shape[2] - 1)
    return np.ascontiguousarray(values[:, rows[:, None], cols])


@torch.inference_mode()
def refine(head, values, band, device, *, tile=TILE, return_logits=False):
    result = values[0] * SCALE if return_logits else values[0] >= 0
    editable = np.zeros(result.shape, dtype=bool)
    editable.ravel()[band] = True
    rows, cols = np.unravel_index(band, result.shape)
    across = (result.shape[1] + tile - 1) // tile
    for block in np.unique((rows // tile) * across + cols // tile):
        top, left = (block // across) * tile, (block % across) * tile
        height, width = min(tile, result.shape[0] - top), min(tile, result.shape[1] - left)
        region = np.s_[top:top + height, left:left + width]
        patch = torch.from_numpy(native_crop(values, top, left, height, width)).unsqueeze(0).to(device)
        axes = ((), (-1,), (-2,), (-2, -1))
        batch = torch.cat([patch.flip(dims) for dims in axes])
        predictions = head(batch).split(1)
        score = torch.stack([pred.flip(dims) for pred, dims in zip(predictions, axes)]).mean(0)
        core = score[0, 0, HALO:HALO + height, HALO:HALO + width]
        change = core if return_logits else core >= 0
        np.copyto(result[region], change.cpu().numpy(), where=editable[region])
    return result


def balanced(records, count, seed):
    ranked = sorted(records, key=lambda record: (record.fraction, record.image_id))
    rng = np.random.default_rng(seed)
    return [ranked[int(rng.choice(group))] for group in np.array_split(np.arange(len(ranked)), count)]


def study(smoke):
    _, _, held, _, primary = hybrid.study_inputs(smoke)
    parent = json.loads((hybrid.TRIAL / "report.json").read_text(encoding="utf-8"))
    previous = json.loads((hybrid.V1_TRIAL / "report.json").read_text(encoding="utf-8"))
    splits = [json.loads((folder / "split.json").read_text(encoding="utf-8"))
              for folder in (hybrid.RUNS / hybrid.SPLITS[0], hybrid.RUNS / hybrid.SMALL, hybrid.SAM_RUN)]
    pool = set.intersection(*(set(split["train"]) for split in splits)) - set(parent["fit_folds"]) - set(previous["fit_ids"])
    reference = {row["id"]: row["refined"] for row in parent["rows"]}
    if not parent["approved"] or len(reference) != 500 or pool & set(reference) or not {r.image_id for r in held} <= set(reference):
        raise ValueError("Expected disjoint fit and held-out records for the approved parent")
    records = [r for r in read_records(hybrid.ROOT / "dataset", "train") if r.image_id in pool]
    pilot = {r.image_id for r in balanced(records, 64, 96737)}
    fit = balanced([r for r in records if r.image_id not in pilot], 10 if smoke else FIT, SEED)
    return fit, held, primary, reference


def cache(records, models, heads, device):
    count, side = PATCHES * len(records), CORE + 2 * HALO
    inputs = np.empty((count, CHANNELS, side, side), dtype=np.float16)
    targets = np.empty((count, CORE, CORE), dtype=np.int8)
    weights = np.empty(count, dtype=np.float32)
    rng = np.random.default_rng(SEED)
    annotations = {r.image_id: r.annotation for r in records}
    used = 0
    for record, _, band, maps in hybrid.frozen_maps(records, models, device, "[native contour: fit patches]"):
        if not len(band):
            continue
        values = native_field(maps, band, heads, device)
        truth = decode_rle(annotations[record.image_id], record.height, record.width).astype(bool)
        editable = np.zeros(truth.shape, dtype=bool)
        editable.ravel()[band] = True
        importance = np.clip(len(band) / max(1, np.count_nonzero(truth | (values[0] >= 0))), 0.03, 2.0)
        centers = rng.choice(band, min(PATCHES, len(band)), replace=False)
        for row, col in zip(*np.unravel_index(centers, truth.shape)):
            top, left = row - CORE // 2, col - CORE // 2
            inputs[used] = native_crop(values, top, left, CORE, CORE)
            rows, cols = top + np.arange(CORE), left + np.arange(CORE)
            inside = ((rows >= 0) & (rows < record.height))[:, None] & ((cols >= 0) & (cols < record.width))
            index = np.ix_(rows.clip(0, record.height - 1), cols.clip(0, record.width - 1))
            targets[used] = np.where(inside & editable[index], truth[index], -1)
            weights[used] = importance
            used += 1
    if not used:
        raise ValueError("No contour training patches")
    return tuple(torch.from_numpy(array[:used]) for array in (inputs, targets, weights))


def train(cache_, device, smoke):
    inputs, targets, weights = cache_
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    head = ContourHead().to(device).train()
    ema = ModelEMA(head, 0.98)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.005)
    epochs = 2 if smoke else EPOCHS
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.0001)
    weights = weights / weights.mean()
    for epoch in range(epochs):
        total = 0.0
        for batch in torch.randperm(len(inputs)).split(64):
            values = inputs[batch].to(device, torch.float32)
            labels = targets[batch].to(device)
            turns = int(rng.integers(4))
            values, labels = values.rot90(turns, (-2, -1)), labels.rot90(turns, (-2, -1))
            if rng.integers(2):
                values, labels = values.flip((-1,)), labels.flip((-1,))
            scores = head(values)[:, 0, HALO:-HALO, HALO:-HALO]
            base = SCALE * values[:, 0, HALO:-HALO, HALO:-HALO]
            valid = labels >= 0
            bce = F.binary_cross_entropy_with_logits(scores, labels.clamp_min(0).float(), reduction="none")
            losses = ((bce + 0.0015 * (scores - base).square()) * valid).sum((1, 2)) / valid.sum((1, 2)).clamp_min(1)
            loss = (losses * weights[batch].to(device)).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 2.0, error_if_nonfinite=True)
            optimizer.step()
            ema.update(head)
            total += float(loss.detach()) * len(batch)
        schedule.step()
        print(f"epoch {epoch + 1}/{epochs}: weighted loss {total / len(inputs):.6f}", flush=True)
    head.load_trainable_state(ema.shadow)
    return head.eval(), ema.updates


def evaluate(held, primary, reference, models, heads, head, device):
    annotations = {r.image_id: r.annotation for r in held}
    rows = []
    for record, _, band, maps in hybrid.frozen_maps(held, models, device, "[paired: public 0.96737 vs contour]"):
        values = native_field(maps, band, heads, device)
        parent = values[0] >= 0
        pred = refine(head, values, band, device)
        truth = decode_rle(annotations[record.image_id], record.height, record.width).astype(bool)
        row = {"id": record.image_id, "changed": int((pred != parent).sum())}
        for name, mask in (("incumbent", parent), ("refined", pred)):
            iou, recall = binary_metrics(int((truth & mask).sum()), int(mask.sum()), int(truth.sum()))
            row[name] = {"iou": iou, "recall": recall}
        if any(abs(row["incumbent"][key] - reference[record.image_id][key]) > 1e-6 for key in ("iou", "recall")):
            raise ValueError(f"Failed to reproduce public incumbent on {record.image_id}")
        rows.append(row)
    overall = paired_head_metrics(rows)
    first = paired_head_metrics([row for row in rows if row["id"] in primary])
    second = paired_head_metrics([row for row in rows if row["id"] not in primary])
    passed = (len(rows) == 500 and overall["delta_miou"] >= 0.0005 and overall["ci95"][0] > 0
              and overall["without_top_five"] > 0 and overall["delta_recall"] >= -0.0003
              and min(first["delta_miou"], second["delta_miou"]) > 0)
    means = {tag: {key: float(np.mean([row[tag][key] for row in rows])) for key in ("iou", "recall")}
             for tag in ("incumbent", "refined")}
    return {"approved": bool(passed), "all": overall, "primary_251": first, "secondary_249": second, "means": means}, rows


def trial(device, smoke):
    if not smoke and TRIAL.exists() and any(TRIAL.iterdir()):
        raise FileExistsError(TRIAL)
    started = perf_counter()
    fit, held, primary, reference = study(smoke)
    heads, digest = frozen_parent(device)
    models = hybrid.sources(device)
    cached = cache(fit, models, heads, device)
    patches = len(cached[0])
    head, updates = train(cached, device, smoke)
    del cached
    report, rows = evaluate(held, primary, reference, models, heads, head, device)
    report.update(n_fit=len(fit), n_validation=len(held), patches=patches, ema_updates=updates,
                  parameters=sum(p.numel() for p in head.parameters()), seconds=perf_counter() - started)
    print(json.dumps(report, indent=2), flush=True)
    if not smoke:
        TRIAL.mkdir(parents=True, exist_ok=True)
        with (TRIAL / "report.json").open("x", encoding="utf-8") as stream:
            json.dump({**report, "parent_sha256": digest, "fit_ids": [r.image_id for r in fit], "rows": rows}, stream, indent=2)
        if report["approved"]:
            torch.save({"format": FORMAT, "approved": True, "parent_sha256": digest, "head": head.trainable_state()}, TRIAL / "context.pt")
    return report["approved"]


def export(data, images, output, device):
    if output.exists():
        raise FileExistsError(output)
    saved = torch.load(TRIAL / "context.pt", map_location="cpu", weights_only=True)
    heads, digest = frozen_parent(device)
    if saved["format"] != FORMAT or not saved["approved"] or saved["parent_sha256"] != digest:
        raise ValueError("Refusing unvalidated contour weights or an incompatible parent")
    head = ContourHead().to(device).eval()
    head.load_trainable_state(saved["head"])
    records = hybrid.test_records(data, images)
    rows = []
    for record, _, band, maps in hybrid.frozen_maps(records, hybrid.sources(device), device, "[contour export]"):
        mask = refine(head, native_field(maps, band, heads, device), band, device)
        if mask.shape != (record.height, record.width):
            raise ValueError(f"Unexpected dimensions for {record.image_id}")
        rows.append((record.image_id, encode_rle(mask, "column")))
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("ID", "Predicted"))
        writer.writerows(rows)
    print(f"Wrote {len(rows)} native masks to {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Frozen public 0.96737 fusion plus local native contour context.")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("trial")
    run.add_argument("--smoke", action="store_true")
    run.add_argument("--export-if-better", action="store_true")
    predict = commands.add_parser("predict")
    source = predict.add_mutually_exclusive_group()
    source.add_argument("--images", type=Path)
    source.add_argument("--data", type=Path, default=hybrid.ROOT / "dataset")
    predict.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("The frozen backbones require a BF16-capable CUDA GPU")
    device = torch.device("cuda")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    hybrid.set_keep_awake(True)
    try:
        if args.command == "predict":
            export(args.data, args.images, args.output, device)
        elif trial(device, args.smoke) and not args.smoke and args.export_if_better:
            export(hybrid.ROOT / "dataset", None, PUBLIC, device)
    finally:
        hybrid.set_keep_awake(False)


if __name__ == "__main__":
    main()