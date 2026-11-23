import argparse
import csv
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image
from scipy import ndimage
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm

import deadline_sam_hybrid as hybrid
import native_contour_context as contour
from localization.data import YCBCR_VALID_LUT, decode_rle, encode_rle, read_records
from localization.ema import ModelEMA
from localization.models.base import SegmentationModel
from localization.training import binary_metrics
from small_boundary_trial import paired_head_metrics


FORMAT = "cityu-independent-native-experts-v1"
TRIAL = hybrid.RUNS / "native_multiscale_expert_v1"
PUBLIC = hybrid.ROOT / "submissions" / "native_multiscale_expert_v1_web.csv"
SEED, FIT, CAL, EPOCHS = 96869, 4096, 256, 20
PATCHES, SIDE, MARGIN, BATCH = 12, 128, 24, 32
TILE, HALO, RADIUS = 256, 80, 16
STRENGTHS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25)


def native_features(rgb, lut):
    if rgb.dtype != torch.uint8 or rgb.ndim != 4 or rgb.shape[1] != 3:
        raise ValueError("Expected a batch of native uint8 RGB, without labels or resizing")
    red, green, blue = rgb.unbind(1)
    index = (red.int() << 16) + (green.int() << 8) + blue.int()
    invalid = (~lut[index.long()]).unsqueeze(1).float()
    observed = ((rgb.amin(1) > 0) & (rgb.amax(1) < 255)).unsqueeze(1).float()
    color = rgb.float() / 255.0
    def pooled(values, size):
        return F.avg_pool2d(values, size, 1, padding=size // 2, count_include_pad=False)
    detail = color - pooled(color, 3)
    chroma = torch.cat((detail[:, :1] - detail[:, 1:2], detail[:, 2:3] - detail[:, 1:2]), 1)
    values = torch.cat((2 * color - 1, 2 * invalid - 1, 2 * observed - 1,
                        2 * pooled(invalid, 5) - 1, 2 * pooled(invalid, 17) - 1,
                        (32 * detail).clamp(-1, 1), (48 * chroma).clamp(-1, 1)), 1)
    return values.contiguous(memory_format=torch.channels_last)


class Residual(nn.Module):
    def __init__(self, width, dilation=1):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(width, width, 3, padding=dilation, dilation=dilation),
                                 nn.SiLU(), nn.Conv2d(width, width, 1))

    def forward(self, values):
        return values + 0.5 * self.net(values)


class NativeExpert(SegmentationModel):
    def __init__(self):
        super().__init__()
        widths = (24, 32, 48, 64)
        self.stem = nn.Sequential(nn.Conv2d(12, widths[0], 3, padding=1), nn.SiLU(), Residual(widths[0]))
        self.down = nn.ModuleList(nn.Sequential(nn.AvgPool2d(2), nn.Conv2d(low, high, 1), nn.SiLU(), Residual(high))
                                  for low, high in zip(widths[:-1], widths[1:]))
        self.mid = Residual(widths[-1], 2)
        self.up = nn.ModuleList(nn.Sequential(nn.Conv2d(high + low, low, 1), nn.SiLU(), Residual(low))
                                for low, high in reversed(list(zip(widths[:-1], widths[1:]))))
        self.readout = nn.Conv2d(widths[0], 2, 1)

    def forward(self, values):
        skips = [self.stem(values)]
        for stage in self.down:
            skips.append(stage(skips[-1]))
        hidden = self.mid(skips.pop())
        for stage, skip in zip(self.up, reversed(skips)):
            hidden = F.interpolate(hidden, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            hidden = stage(torch.cat((skip, hidden), 1))
        return self.readout(hidden)


def crop_axes(shape, top, left, height, width):
    return (np.arange(top, top + height).clip(0, shape[0] - 1),
            np.arange(left, left + width).clip(0, shape[1] - 1))


def patches(record, rng, *, return_positions=False):
    truth = decode_rle(record.annotation, record.height, record.width)
    with Image.open(record.path) as source:
        if source.size != (record.width, record.height):
            raise ValueError(f"Native dimensions differ: {record.image_id}")
        rgb = np.asarray(source.convert("RGB"))
    boundary = np.flatnonzero(ndimage.maximum_filter(truth, size=3, mode="nearest") !=
                              ndimage.minimum_filter(truth, size=3, mode="nearest"))
    colors = rgb.reshape(-1, 3)[boundary]
    hard = boundary[(colors.min(1) <= 5) | (colors.max(1) >= 250) | (np.ptp(colors, axis=1) <= 12)]
    positive = np.flatnonzero(truth)
    uniform = rng.integers(truth.size, size=PATCHES)
    def choose(points, count):
        return rng.choice(points if len(points) else uniform, count, replace=True)
    centers = np.concatenate((choose(boundary, 8), choose(hard if len(hard) else boundary, 2),
                              choose(positive, 1), uniform[-1:]))
    result = np.empty((PATCHES, 4, SIDE, SIDE), dtype=np.uint8)
    positions = []
    for index, (row, col) in enumerate(zip(*np.unravel_index(centers, truth.shape))):
        top, left = np.array((row, col)) - SIDE // 2 + rng.integers(-20, 21, size=2)
        positions.append((int(top), int(left)))
        rows, cols = crop_axes(truth.shape, top, left, SIDE, SIDE)
        native = np.ix_(rows, cols)
        result[index, :3] = rgb[native].transpose(2, 0, 1)
        real_y, real_x = top + np.arange(SIDE), left + np.arange(SIDE)
        real = ((real_y >= 0) & (real_y < record.height))[:, None] & ((real_x >= 0) & (real_x < record.width))
        result[index, 3] = np.where(real, truth[native], 255)
    return (result, positions) if return_positions else result


def expert_loss(output, target):
    valid = target != 255
    truth = (target == 1).float().unsqueeze(1)
    known = valid.float().unsqueeze(1)
    def edge(size):
        high = F.max_pool2d(truth, size, 1, size // 2)
        low = -F.max_pool2d(-truth, size, 1, size // 2)
        return high - low
    core = (slice(None), slice(None), slice(MARGIN, -MARGIN), slice(MARGIN, -MARGIN))
    weights = ((1 + 3 * edge(5)) * known)[core]
    edge_truth = edge(3)[core]
    truth, known = truth[core], known[core]
    mask, boundary = output.float()[core].split(1, dim=1)
    bce = F.binary_cross_entropy_with_logits(mask, truth, reduction="none")
    per_crop = (weights * bce).sum((1, 2, 3)) / weights.sum((1, 2, 3)).clamp_min(1)
    probability = mask.sigmoid()
    dice = 1 - (2 * (probability * truth * known).sum((1, 2, 3)) + 1) / (((probability + truth) * known).sum((1, 2, 3)) + 1)
    with_fg = (truth * known).sum((1, 2, 3)) > 0
    edge_weights = (1 + 4 * edge_truth) * known
    edge_bce = F.binary_cross_entropy_with_logits(boundary, edge_truth, reduction="none")
    edge_loss = (edge_bce * edge_weights).sum((1, 2, 3)) / edge_weights.sum((1, 2, 3)).clamp_min(1)
    return (per_crop + 0.25 * dice * with_fg + 0.15 * edge_loss).mean()


def editable(mask):
    size = 2 * RADIUS + 1
    return np.flatnonzero(ndimage.maximum_filter(mask, size=size, mode="nearest") !=
                          ndimage.minimum_filter(mask, size=size, mode="nearest"))


@torch.inference_mode()
def expert_points(experts, rgb, points, lut, device, *, tile=TILE):
    if tile % 8 or not experts:
        raise ValueError("Need trained experts and an eight-aligned tile")
    result = np.empty(len(points), dtype=np.float32)
    if not len(points):
        return result
    height, width = rgb.shape[:2]
    rows, cols = np.unravel_index(points, (height, width))
    across = (width + tile - 1) // tile
    blocks = (rows // tile) * across + cols // tile
    order = np.argsort(blocks, kind="stable")
    for part in np.split(order, 1 + np.flatnonzero(np.diff(blocks[order]))):
        top, left = (blocks[part[0]] // across) * tile, (blocks[part[0]] % across) * tile
        core_h, core_w = min(tile, height - top), min(tile, width - left)
        full_h, full_w = 2 * HALO + 8 * ((core_h + 7) // 8), 2 * HALO + 8 * ((core_w + 7) // 8)
        row_idx, col_idx = crop_axes((height, width), top - HALO, left - HALO, full_h, full_w)
        patch = np.ascontiguousarray(rgb[np.ix_(row_idx, col_idx)].transpose(2, 0, 1))
        pixels = torch.from_numpy(patch).unsqueeze(0).to(device)
        values = native_features(torch.cat((pixels, pixels.flip((-1,)))), lut)
        total = None
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            for model in experts:
                logits = model(values)[:, 0].float()
                score = logits[0] + logits[1].flip((-1,))
                total = score if total is None else total + score
        native = (total / (2 * len(experts)))[HALO:HALO + core_h, HALO:HALO + core_w].cpu().numpy()
        result[part] = native[rows[part] - top, cols[part] - left]
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite expert output")
    return result


def votes(parent, expert, strength):
    return np.clip(parent, -6.0, 6.0) + strength * np.clip(expert, -10.0, 10.0) >= 0.0


def json_file(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, payload):
    temporary = path.with_name(path.name + ".partial")
    if path.suffix == ".json":
        temporary.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    else:
        torch.save(payload, temporary)
    os.replace(temporary, path)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def study(smoke):
    records = {r.image_id: r for r in read_records(hybrid.ROOT / "dataset", "train")}
    upstream = [json_file(folder / "split.json") for folder in (hybrid.RUNS / hybrid.SPLITS[0], hybrid.RUNS / hybrid.SMALL, hybrid.SAM_RUN)]
    if any(set(split["train"]) & set(split["validation"]) for split in upstream):
        raise ValueError("Overlapping upstream splits")
    train = set.intersection(*(set(split["train"]) for split in upstream))
    held = set.intersection(*(set(split["validation"]) for split in upstream))
    parent, fusion, boundary = [json_file(folder / "report.json") for folder in (contour.TRIAL, hybrid.TRIAL, hybrid.V1_TRIAL)]
    reference = {row["id"]: row["refined"] for row in parent["rows"]}
    prior_fits = set(parent["fit_ids"]) | set(fusion["fit_folds"]) | set(boundary["fit_ids"])
    primary = {row["id"] for row in boundary["rows"]}
    if (not parent["approved"] or not fusion["approved"] or len(reference) != 500 or len(primary) != 251
            or not primary <= held or held != set(reference) or not prior_fits <= train or train & held):
        raise ValueError("Expected the exact untouched-by-training 500-image incumbent split")
    calibration = contour.balanced([records[key] for key in sorted(train - prior_fits)], CAL, SEED)
    cal_ids = {r.image_id for r in calibration}
    fit = contour.balanced([records[key] for key in sorted(train - cal_ids)], FIT, SEED + 1)
    validation = [records[key] for key in reference]
    smallest = {r.image_id for r in sorted(validation, key=lambda r: (r.fraction, r.image_id))[:125]}
    if {r.image_id for r in fit} & (cal_ids | held) or cal_ids & (prior_fits | held):
        raise ValueError("Challenger split overlap")
    if smoke:
        fit = contour.balanced(fit, 16, SEED)
        calibration = contour.balanced(calibration, 8, SEED)
        validation = [r for r in validation if r.image_id in primary][:3] + [r for r in validation if r.image_id not in primary][:3]
    return fit, calibration, validation, reference, primary, smallest


def split_stamp(directory, fit, calibration, validation, smoke):
    directory.mkdir(parents=True, exist_ok=True)
    manifest = {"format": FORMAT, "smoke": smoke, "patches": PATCHES, "side": SIDE, "epochs": 2 if smoke else EPOCHS,
                "fit": [r.image_id for r in fit], "calibration": [r.image_id for r in calibration],
                "validation": [r.image_id for r in validation]}
    path = directory / "split.json"
    if path.exists():
        if json_file(path) != manifest:
            raise ValueError("Refusing to resume a different split or recipe")
    else:
        save(path, manifest)
    return digest(path)


def training_cache(directory, records, stamp):
    path, state = directory / "native_uint8.npy", directory / "cache_progress.json"
    shape = (len(records) * PATCHES, 4, SIDE, SIDE)
    if state.exists():
        progress = json_file(state)
        if not path.exists() or progress["split"] != stamp or not 0 <= progress["images"] <= len(records):
            raise ValueError("Incompatible patch cache")
        start = progress["images"]
    else:
        start = 0
    if path.exists():
        data = np.load(path, mmap_mode="r+")
        if data.shape != shape or data.dtype != np.uint8:
            raise ValueError("Patch cache shape or type differs")
    else:
        if shutil.disk_usage(directory).free < int(np.prod(shape)) + 2**30:
            raise OSError("Not enough room for native crops plus 1 GiB headroom")
        data = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8, shape=shape)
    for index in tqdm(range(start, len(records)), initial=start, total=len(records), desc="[stream native RGB + targets]", mininterval=30):
        data[index * PATCHES:(index + 1) * PATCHES] = patches(records[index], np.random.default_rng(SEED + index))
        if (index + 1) % 64 == 0 or index + 1 == len(records):
            data.flush()
            save(state, {"split": stamp, "images": index + 1})
    del data
    return np.load(path, mmap_mode="r")


def make_expert(device):
    return NativeExpert().to(device=device, memory_format=torch.channels_last)


def train_member(directory, data, stamp, member, lut, device, epochs, *, through=None):
    seed = SEED + 1009 * member
    torch.manual_seed(seed)
    model = make_expert(device).train()
    ema = ModelEMA(model, 0.995)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0009, weight_decay=0.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.00004)
    images = np.arange(len(data) // PATCHES)
    images = images[images % 8 != 4 * member]
    weighted = np.concatenate((images, images[images < len(data) // (4 * PATCHES)]))
    indices = (weighted[:, None] * PATCHES + np.arange(PATCHES)).reshape(-1)
    last = directory / f"member{member}_last.pt"
    finished = directory / f"member{member}_ema.pt"
    start, history = 0, []
    if last.exists():
        saved = torch.load(last, map_location="cpu", weights_only=True)
        if (saved["split"], saved["member"], saved["epochs"]) != (stamp, member, epochs):
            raise ValueError("Expert resume metadata differs")
        model.load_trainable_state(saved["model"])
        ema.load_state_dict(saved["ema"])
        optimizer.load_state_dict(saved["optimizer"])
        schedule.load_state_dict(saved["schedule"])
        start, history = saved["completed"], saved["history"]
        del saved
    for epoch in range(start, epochs if through is None else min(epochs, through)):
        rng = np.random.default_rng(seed + 17 * (epoch + 1))
        order = rng.permutation(indices)
        total = torch.zeros((), device=device)
        for offset in range(0, len(order), BATCH):
            batch = torch.from_numpy(data[order[offset:offset + BATCH]]).to(device)
            batch = batch.rot90(int(rng.integers(4)), (-2, -1))
            if rng.integers(2):
                batch = batch.flip((-1,))
            features = native_features(batch[:, :3], lut)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss = expert_loss(model(features), batch[:, 3])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
            optimizer.step()
            ema.update(model)
            total += loss.detach() * len(batch)
        schedule.step()
        history.append(float(total / len(order)))
        save(last, {"split": stamp, "member": member, "epochs": epochs, "completed": epoch + 1, "history": history,
                    "model": model.trainable_state(), "ema": ema.state_dict(), "optimizer": optimizer.state_dict(),
                    "schedule": schedule.state_dict()})
        print(f"expert {member} epoch {epoch + 1}/{epochs}: loss={history[-1]:.5f} ema={ema.updates}", flush=True)
    if len(history) == epochs and not finished.exists():
        save(finished, {"format": FORMAT, "split": stamp, "member": member, "head": ema.state_dict()["shadow"],
                        "fit_images": len(images), "ema_updates": ema.updates, "history": history})


def parent_models(device):
    path = contour.TRIAL / "context.pt"
    fusion, fusion_sha = contour.frozen_parent(device)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["format"] != contour.FORMAT or not saved["approved"] or saved["parent_sha256"] != fusion_sha:
        raise ValueError("Wrong public 0.96868 parent")
    model = contour.ContourHead().to(device).eval()
    model.load_trainable_state(saved["head"])
    return (hybrid.sources(device), fusion, model), digest(path)


def load_experts(states, device):
    if len(states) != 2:
        raise ValueError("Expected the two fixed EMA experts")
    experts = []
    for state in states:
        model = make_expert(device).eval()
        model.load_trainable_state(state)
        experts.append(model)
    return experts


@torch.inference_mode()
def prediction_fields(records, parents, experts, lut, device, label):
    sources, fusion, context = parents
    for record, _, old_band, maps in hybrid.frozen_maps(records, sources, device, label):
        field = contour.native_field(maps, old_band, fusion, device)
        scores = contour.refine(context, field, old_band, device, return_logits=True)
        del field
        points = editable(scores >= 0)
        expert = expert_points(experts, maps[0], points, lut, device)
        yield record, scores, points, expert


def paired_rows(records, parents, experts, lut, device, strengths, label, reference=None):
    annotations = {r.image_id: r.annotation for r in records}
    rows = {strength: [] for strength in strengths}
    for record, scores, points, expert in prediction_fields(records, parents, experts, lut, device, label):
        truth = decode_rle(annotations[record.image_id], record.height, record.width).astype(bool)
        parent = scores >= 0
        truth_points = truth.ravel()[points]
        base_scores = scores.ravel()[points]
        base_points = base_scores >= 0
        true_total, pred_total, overlap = int(truth.sum()), int(parent.sum()), int((truth & parent).sum())
        iou, recall = binary_metrics(overlap, pred_total, true_total)
        if reference is not None and max(abs(reference[record.image_id][name] - value) for name, value in (("iou", iou), ("recall", recall))) > 1e-6:
            raise ValueError(f"Failed to reproduce the 0.96868 parent on {record.image_id}")
        other_tp = overlap - int(np.count_nonzero(base_points & truth_points))
        other_size = pred_total - int(base_points.sum())
        for strength in strengths:
            edited = votes(base_scores, expert, strength)
            improved, coverage = binary_metrics(other_tp + int(np.count_nonzero(edited & truth_points)), other_size + int(edited.sum()), true_total)
            rows[strength].append({"id": record.image_id, "changed": int(np.count_nonzero(edited != base_points)),
                                   "incumbent": {"iou": iou, "recall": recall}, "refined": {"iou": improved, "recall": coverage}})
    return rows


def lock_strength(directory, calibration, parents, experts, lut, device, identity):
    path = directory / "calibration.json"
    if path.exists():
        saved = json_file(path)
        if saved["identity"] != identity or saved["strength"] not in STRENGTHS:
            raise ValueError("Calibration weights or split have changed")
        return saved["strength"]
    rows = paired_rows(calibration, parents, experts, lut, device, STRENGTHS, "[training-only strength calibration]")
    metrics = {strength: paired_head_metrics(group) for strength, group in rows.items()}
    eligible = [strength for strength in STRENGTHS if metrics[strength]["delta_recall"] >= -0.0003]
    strength = max(eligible, key=lambda key: metrics[key]["delta_miou"])
    if metrics[0.0]["delta_miou"] != 0 or metrics[0.0]["wins_ties_losses"] != [0, len(calibration), 0]:
        raise ValueError("Zero strength must exactly reproduce the parent")
    save(path, {"identity": identity, "strength": strength, "grid": metrics, "n_calibration": len(calibration)})
    print("Training-only strength -> (delta IoU, delta recall):", {key: (round(item["delta_miou"], 7), round(item["delta_recall"], 7))
          for key, item in metrics.items()}, "locked:", strength, flush=True)
    return strength


def assess(rows, primary, smallest, strength):
    overall = paired_head_metrics(rows)
    first = paired_head_metrics([row for row in rows if row["id"] in primary])
    second = paired_head_metrics([row for row in rows if row["id"] not in primary])
    tiny = [row for row in rows if row["id"] in smallest]
    tiny_metrics = paired_head_metrics(tiny) if tiny else None
    means = {tag: {key: float(np.mean([row[tag][key] for row in rows])) for key in ("iou", "recall")}
             for tag in ("incumbent", "refined")}
    approved = (len(rows) == 500 and len(tiny) == 125 and strength > 0 and overall["delta_miou"] >= 0.0005
                and overall["ci95"][0] > 0 and overall["without_top_five"] > 0 and overall["delta_recall"] >= -0.0003
                and min(first["delta_miou"], second["delta_miou"], tiny_metrics["delta_miou"]) > 0)
    return {"approved": bool(approved), "all": overall, "primary_251": first, "secondary_249": second,
            "smallest_area_quartile": tiny_metrics, "means": means}


def run(directory, device, *, smoke=False, stage="trial", member=None):
    if stage == "trial" and (directory / "report.json").exists():
        raise FileExistsError(f"Existing trial retained: {directory}")
    started = perf_counter()
    fit, calibration, held, reference, primary, smallest = study(smoke)
    stamp = split_stamp(directory, fit, calibration, held, smoke)
    lut = torch.from_numpy(YCBCR_VALID_LUT.reshape(-1)).to(device)
    members = (0, 1) if member is None else (member,)
    todo = [index for index in members if not (directory / f"member{index}_ema.pt").exists()]
    if todo:
        data = training_cache(directory, fit, stamp)
        for index in todo:
            train_member(directory, data, stamp, index, lut, device, 2 if smoke else EPOCHS)
        del data
    sources = [directory / f"member{index}_ema.pt" for index in members]
    saved = [torch.load(path, map_location="cpu", weights_only=True) for path in sources]
    if any((item["split"], item["format"], item["member"]) != (stamp, FORMAT, index) or len(item["history"]) != (2 if smoke else EPOCHS)
           for index, item in zip(members, saved)):
        raise ValueError("Incompatible expert checkpoint")
    if stage == "fit":
        print("Completed members:", [(item["member"], item["fit_images"], item["ema_updates"]) for item in saved], flush=True)
        return False
    parents, parent_sha = parent_models(device)
    states = [item["head"] for item in saved]
    experts = load_experts(states, device)
    identity = {"split": stamp, "parent_sha256": parent_sha, "expert_sha256": [digest(path) for path in sources]}
    strength = lock_strength(directory, calibration, parents, experts, lut, device, identity)
    if stage == "calibrate":
        print(f"Locked strength {strength}; held-out comparison has not run.", flush=True)
        return False
    rows = paired_rows(held, parents, experts, lut, device, (strength,), "[paired: public 0.96868 vs native experts]", reference)[strength]
    report = assess(rows, primary, smallest, strength)
    report.update(n_fit=len(fit), n_calibration=len(calibration), n_validation=len(held), strength=strength,
                  fit_per_expert=[item["fit_images"] for item in saved], ema_updates=[item["ema_updates"] for item in saved],
                  parameters_per_expert=sum(param.numel() for param in experts[0].parameters()), seconds_this_invocation=perf_counter() - started)
    if not smoke:
        if report["approved"]:
            save(directory / "experts.pt", {"format": FORMAT, "approved": True, "parent_sha256": parent_sha,
                                            "heads": states, "strength": strength})
        save(directory / "report.json", {**report, **identity, "rows": rows})
    print(json.dumps(report, indent=2), flush=True)
    return report["approved"]


def export(data, images, output, device):
    if output.exists():
        raise FileExistsError(output)
    saved = torch.load(TRIAL / "experts.pt", map_location="cpu", weights_only=True)
    parents, parent_sha = parent_models(device)
    if (saved["format"] != FORMAT or not saved["approved"] or saved["parent_sha256"] != parent_sha
            or saved["strength"] not in STRENGTHS[1:]):
        raise ValueError("Refusing an unvalidated model, strength or incompatible parent")
    experts = load_experts(saved["heads"], device)
    lut = torch.from_numpy(YCBCR_VALID_LUT.reshape(-1)).to(device)
    records = hybrid.test_records(data, images)
    rows = []
    for record, scores, points, expert in prediction_fields(records, parents, experts, lut, device, "[native expert export]"):
        if scores.shape != (record.height, record.width):
            raise ValueError(f"Unexpected dimensions for {record.image_id}")
        mask = scores >= 0
        mask.ravel()[points] = votes(scores.ravel()[points], expert, saved["strength"])
        rows.append((record.image_id, encode_rle(mask, "column")))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("ID", "Predicted"))
        writer.writerows(rows)
    print(f"Wrote {len(rows)} native masks to {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Train independent native RGB experts, then challenge public 0.96868 once.")
    commands = parser.add_subparsers(dest="stage", required=True)
    fit = commands.add_parser("fit", help="Resume missing training epochs; never inspect held-out labels.")
    fit.add_argument("--member", type=int, choices=(0, 1))
    calibrate = commands.add_parser("calibrate", help="Lock strength on training-only calibration images.")
    trial = commands.add_parser("trial", help="Resume required stages and evaluate the locked challenger.")
    trial.add_argument("--smoke", action="store_true")
    for stage in (fit, calibrate, trial):
        stage.add_argument("--run-dir", type=Path, default=TRIAL.with_name(TRIAL.name + "_retrain"),
                           help="Working directory for fitting and evaluation; defaults to a sibling of the published weights.")
    predict = commands.add_parser("predict")
    source = predict.add_mutually_exclusive_group()
    source.add_argument("--images", type=Path)
    source.add_argument("--data", type=Path, default=hybrid.ROOT / "dataset")
    predict.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("The frozen public incumbent requires BF16-capable CUDA")
    device = torch.device("cuda")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    hybrid.set_keep_awake(True)
    try:
        if args.stage == "predict":
            export(args.data, args.images, args.output, device)
        elif getattr(args, "smoke", False):
            with tempfile.TemporaryDirectory(prefix="cityu_expert_smoke_") as directory:
                run(Path(directory), device, smoke=True)
        else:
            if args.run_dir.resolve() == TRIAL.resolve():
                parser.error("Choose a --run-dir other than the published checkpoint directory")
            run(args.run_dir, device, stage=args.stage, member=getattr(args, "member", None))
    finally:
        hybrid.set_keep_awake(False)


if __name__ == "__main__":
    main()