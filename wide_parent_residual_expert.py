
"""Wide parent-conditioned residual experts with a 32-pixel editable band."""
import argparse
import csv
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import native_multiscale_expert as base
from localization.ema import ModelEMA

FORMAT = "cityu-wide-parent-residual-v4-r32"
WIDTHS = (48, 64, 96, 128)
CORRECTION_WIDTH = 48
RADIUS = 32
RUN = base.hybrid.RUNS / "native_parent_residual_wide_r32_v4"


class ParentResidualExpert(base.SegmentationModel):
    def __init__(self):
        super().__init__()
        widths=WIDTHS
        self.stem=nn.Sequential(nn.Conv2d(13,widths[0],3,padding=1),nn.SiLU(),base.Residual(widths[0]))
        self.down=nn.ModuleList(
            nn.Sequential(nn.AvgPool2d(2),nn.Conv2d(low,high,1),nn.SiLU(),base.Residual(high))
            for low,high in zip(widths[:-1],widths[1:]))
        self.mid=base.Residual(widths[-1],2)
        self.up=nn.ModuleList(
            nn.Sequential(nn.Conv2d(high+low,low,1),nn.SiLU(),base.Residual(low))
            for low,high in reversed(list(zip(widths[:-1],widths[1:]))))
        self.boundary=nn.Conv2d(widths[0],1,1)
        self.correction=nn.Sequential(
            nn.Conv2d(widths[0]+1,CORRECTION_WIDTH,3,padding=1),nn.SiLU(),
            nn.Conv2d(CORRECTION_WIDTH,1,1))
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)

    def forward(self, values):
        if values.ndim != 4 or values.shape[1] != 13:
            raise ValueError("Expected 12 native features plus parent probability")
        skips = [self.stem(values)]
        for stage in self.down:
            skips.append(stage(skips[-1]))
        hidden = self.mid(skips.pop())
        for stage, skip in zip(self.up, reversed(skips)):
            hidden = F.interpolate(hidden, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            hidden = stage(torch.cat((skip, hidden), 1))
        boundary = self.boundary(hidden)
        delta = self.correction(torch.cat((hidden, boundary.sigmoid()), 1))
        return torch.cat((delta, boundary), 1)


def features(rgb, parent, lut):
    return torch.cat((base.native_features(rgb, lut), parent[:, None].sigmoid()), 1).contiguous(
        memory_format=torch.channels_last)


def corrected_output(output, parent, band):
    mask = parent[:, None].float() + band[:, None].float() * output[:, :1].float()
    return torch.cat((mask, output[:, 1:2].float()), 1)


def augment(tensors, rotations, flip):
    return tuple(t.rot90(rotations, (-2, -1)).flip((-1,)) if flip
                 else t.rot90(rotations, (-2, -1)) for t in tensors)


def editable(mask):
    size=2*RADIUS+1
    return np.flatnonzero(base.ndimage.maximum_filter(mask,size=size,mode="nearest") !=
                          base.ndimage.minimum_filter(mask,size=size,mode="nearest"))


def expand_band(cached_band, radius_delta):
    if radius_delta < 0 or radius_delta > base.MARGIN:
        raise ValueError("Cached band cannot be expanded exactly over the supervised core")
    return base.ndimage.maximum_filter(cached_band,size=(1,2*radius_delta+1,2*radius_delta+1),mode="nearest")


def prepare(directory):
    import parent_cache as previous
    source=previous.RUN
    fit,calibration,held,source_stamp=previous.prepare(source)
    previous.complete_cache(source,fit,source_stamp)
    old=base.json_file(source/"split.json")
    if old["radius"] != 16:
        raise ValueError("Expected the original 16-pixel source cache")
    delta=RADIUS-old["radius"]
    if not 0 <= delta <= base.MARGIN:
        raise ValueError("Need more cache context for this editable radius")
    parent_sha=base.digest(base.contour.TRIAL/"context.pt")
    if parent_sha != old["parent_sha256"]:
        raise ValueError("Frozen parent changed")
    manifest=dict(old,format=FORMAT,radius=RADIUS,widths=list(WIDTHS),
                  correction_width=CORRECTION_WIDTH,parent_cache_source_split=source_stamp,
                  band_derivation="dilate cached band16 by 16; exact on valid supervised core")
    directory.mkdir(parents=True,exist_ok=True)
    path=directory/"split.json"
    if path.exists():
        if base.json_file(path) != manifest:
            raise ValueError("Different architecture, radius, parent or recipe in this run")
    else: base.save(path,manifest)
    stamp=base.digest(path)
    for name in ("native_uint8.npy","parent_logits.npy"):
        target=directory/name
        if not target.exists(): target.symlink_to((source/name).resolve())
        if target.resolve() != (source/name).resolve():
            raise ValueError("Wrong reused image or parent cache")
    shape=(len(fit)*base.PATCHES,base.SIDE,base.SIDE)
    target=directory/"parent_band.npy"
    if target.exists():
        band=np.load(target,mmap_mode="r+")
        if band.shape != shape or band.dtype != np.uint8:
            raise ValueError("Incompatible wider-band cache")
    else:
        band=np.lib.format.open_memmap(target,mode="w+",dtype=np.uint8,shape=shape)
    progress=directory/"band_progress.json"
    state=base.json_file(progress) if progress.exists() else dict(split=stamp,images=0)
    if state["split"] != stamp or not 0 <= state["images"] <= len(fit):
        raise ValueError("Band-cache resume differs")
    source_band=np.load(source/"parent_band.npy",mmap_mode="r")
    for start in range(state["images"],len(fit),32):
        end=min(start+32,len(fit))
        selected=slice(start*base.PATCHES,end*base.PATCHES)
        band[selected]=expand_band(source_band[selected],delta)
        band.flush()
        base.save(progress,dict(split=stamp,images=end))
        if end%512==0: print("Prepared exact 32-pixel bands",end,"/",len(fit),flush=True)
    del band,source_band
    return fit,calibration,held,stamp


@torch.inference_mode()
def parent_fields(records, parents, device, label):
    sources, fusion, context = parents
    for record, _, old_band, maps in base.hybrid.frozen_maps(records, sources, device, label):
        field = base.contour.native_field(maps, old_band, fusion, device)
        scores = base.contour.refine(context, field, old_band, device, return_logits=True)
        del field
        if scores.shape != (record.height, record.width) or not np.isfinite(scores).all():
            raise ValueError("Invalid parent logits")
        yield record, maps[0], scores


def complete_cache(directory,fit,stamp):
    state=base.json_file(directory/"band_progress.json")
    if state != dict(split=stamp,images=len(fit)):
        raise ValueError("Wider-band cache is incomplete")


def make_model(device):
    return ParentResidualExpert().to(device=device, memory_format=torch.channels_last)


def train_member(directory, member, device, *, epochs=base.EPOCHS, through=None, smoke_images=None):
    fit, _, _, stamp = prepare(directory)
    if smoke_images is None:
        complete_cache(directory, fit, stamp)
    seed = base.SEED + 1009 * member
    torch.manual_seed(seed)
    model = make_model(device).train()
    ema = ModelEMA(model, 0.995)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0009, weight_decay=0.003)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.00004)
    data = np.load(directory / "native_uint8.npy", mmap_mode="r")
    parents = np.load(directory / "parent_logits.npy", mmap_mode="r")
    bands = np.load(directory / "parent_band.npy", mmap_mode="r")
    count = len(fit) if smoke_images is None else smoke_images
    images = np.arange(count)
    images = images[images % 8 != 4 * member]
    weighted = np.concatenate((images, images[images < count // 4]))
    indices = (weighted[:, None] * base.PATCHES + np.arange(base.PATCHES)).reshape(-1)
    last, finished = directory / f"member{member}_last.pt", directory / f"member{member}_ema.pt"
    history, start = [], 0
    if last.exists():
        saved = torch.load(last, map_location="cpu", weights_only=True)
        if (saved["format"], saved["split"], saved["member"], saved["epochs"]) != (FORMAT, stamp, member, epochs):
            raise ValueError("Residual expert resume metadata differs")
        model.load_trainable_state(saved["model"])
        ema.load_state_dict(saved["ema"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["schedule"])
        history, start = saved["history"], saved["completed"]
    lut = torch.from_numpy(base.YCBCR_VALID_LUT.reshape(-1)).to(device)
    for epoch in range(start, epochs if through is None else min(epochs, through)):
        rng = np.random.default_rng(seed + 17 * (epoch + 1))
        order = rng.permutation(indices)
        total = torch.zeros((), device=device)
        for offset in range(0, len(order), base.BATCH):
            selected = order[offset:offset + base.BATCH]
            rgb_target = torch.from_numpy(data[selected]).to(device)
            parent = torch.from_numpy(parents[selected]).to(device)
            band = torch.from_numpy(bands[selected]).to(device)
            k, flip = int(rng.integers(4)), bool(rng.integers(2))
            rgb_target, parent, band = augment((rgb_target, parent, band), k, flip)
            values = features(rgb_target[:, :3], parent, lut)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                output = corrected_output(model(values), parent, band)
                loss = base.expert_loss(output, rgb_target[:, 3])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
            optimizer.step()
            ema.update(model)
            total += loss.detach() * len(selected)
        scheduler.step()
        history.append(float(total / len(order)))
        base.save(last, dict(format=FORMAT, split=stamp, member=member, epochs=epochs,
                             completed=epoch + 1, history=history, model=model.trainable_state(),
                             ema=ema.state_dict(), optimizer=optimizer.state_dict(), schedule=scheduler.state_dict()))
        print(f"residual expert {member} epoch {epoch+1}/{epochs}: loss={history[-1]:.6f} ema={ema.updates}", flush=True)
    if len(history) == epochs and not finished.exists():
        base.save(finished, dict(format=FORMAT, split=stamp, member=member,
                                head=ema.state_dict()["shadow"], history=history,
                                fit_images=len(images), ema_updates=ema.updates))


def load_experts(directory, device):
    states = [torch.load(directory / f"member{i}_ema.pt", map_location="cpu", weights_only=True) for i in (0, 1)]
    stamp = base.digest(directory / "split.json")
    models = []
    for i, state in enumerate(states):
        if (state["format"], state["split"], state["member"]) != (FORMAT, stamp, i) or len(state["history"]) != base.EPOCHS:
            raise ValueError("Incompatible residual checkpoint")
        model = make_model(device).eval()
        model.load_trainable_state(state["head"])
        models.append(model)
    return models, states


@torch.inference_mode()
def correction_points(experts, rgb, parent, points, lut, device, *, tile=base.TILE):
    if tile % 8 or not experts:
        raise ValueError("Need experts and an eight-aligned tile")
    result = np.empty(len(points), dtype=np.float32)
    if not len(points):
        return result
    height, width = rgb.shape[:2]
    if parent.shape != (height, width):
        raise ValueError("Parent and RGB dimensions differ")
    rows, cols = np.unravel_index(points, (height, width))
    across = (width + tile - 1) // tile
    blocks = (rows // tile) * across + cols // tile
    order = np.argsort(blocks, kind="stable")
    for part in np.split(order, 1 + np.flatnonzero(np.diff(blocks[order]))):
        top, left = (blocks[part[0]] // across) * tile, (blocks[part[0]] % across) * tile
        core_h, core_w = min(tile, height - top), min(tile, width - left)
        full_h = 2 * base.HALO + 8 * ((core_h + 7) // 8)
        full_w = 2 * base.HALO + 8 * ((core_w + 7) // 8)
        axes = base.crop_axes((height, width), top - base.HALO, left - base.HALO, full_h, full_w)
        patch = np.ascontiguousarray(rgb[np.ix_(*axes)].transpose(2, 0, 1))
        prior = np.ascontiguousarray(parent[np.ix_(*axes)])
        pixels = torch.from_numpy(patch).unsqueeze(0).to(device)
        prior = torch.from_numpy(prior).unsqueeze(0).to(device)
        values = features(torch.cat((pixels, pixels.flip((-1,)))),
                          torch.cat((prior, prior.flip((-1,)))), lut)
        total = None
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            for model in experts:
                delta = model(values)[:, 0].float()
                score = delta[0] + delta[1].flip((-1,))
                total = score if total is None else total + score
        native = (total / (2 * len(experts)))[base.HALO:base.HALO + core_h, base.HALO:base.HALO + core_w].cpu().numpy()
        result[part] = native[rows[part] - top, cols[part] - left]
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite residual correction")
    return result


def votes(parent, delta, strength):
    return parent + strength * delta >= 0


def paired_rows(records, parents, experts, lut, device, strengths, label):
    annotations = {r.image_id:r.annotation for r in records}
    groups = {strength:[] for strength in strengths}
    for record, rgb, scores in parent_fields(records, parents, device, label):
        truth = base.decode_rle(annotations[record.image_id], record.height, record.width).astype(bool)
        parent = scores >= 0
        points = editable(parent)
        delta = correction_points(experts, rgb, scores, points, lut, device)
        local_truth, original = truth.ravel()[points], parent.ravel()[points]
        total_true, total_pred = int(truth.sum()), int(parent.sum())
        overlap = int((truth & parent).sum())
        iou, recall = base.binary_metrics(overlap, total_pred, total_true)
        outside_overlap = overlap - int((local_truth & original).sum())
        outside_pred = total_pred - int(original.sum())
        for strength in strengths:
            edited = votes(scores.ravel()[points], delta, strength)
            improved, coverage = base.binary_metrics(outside_overlap + int((local_truth & edited).sum()),
                                                     outside_pred + int(edited.sum()), total_true)
            groups[strength].append(dict(id=record.image_id, changed=int((edited != original).sum()),
                                         incumbent=dict(iou=iou, recall=recall),
                                         refined=dict(iou=improved, recall=coverage)))
    return groups



def evaluate(directory, device):
    started = perf_counter()
    fit, calibration, held, stamp = prepare(directory)
    if (directory / "report.json").exists():
        print("Existing evaluation retained", directory / "report.json", flush=True)
        return
    complete_cache(directory, fit, stamp)
    experts, states = load_experts(directory, device)
    parents, parent_sha = base.parent_models(device)
    if parent_sha != base.json_file(directory / "split.json")["parent_sha256"]:
        raise ValueError("Parent changed")
    identity = dict(split=stamp, parent_sha256=parent_sha,
                    expert_sha256=[base.digest(directory / f"member{i}_ema.pt") for i in (0, 1)])
    lut = torch.from_numpy(base.YCBCR_VALID_LUT.reshape(-1)).to(device)
    calibration_path = directory / "calibration.json"
    if calibration_path.exists():
        saved = base.json_file(calibration_path)
        if saved["identity"] != identity or saved["strength"] not in base.STRENGTHS:
            raise ValueError("Calibration identity changed")
        strength = saved["strength"]
    else:
        groups = paired_rows(calibration, parents, experts, lut, device, base.STRENGTHS,
                             "[residual training-only calibration]")
        grid = {key:base.paired_head_metrics(rows) for key, rows in groups.items()}
        assert grid[0.0]["delta_miou"] == 0
        eligible = [key for key in base.STRENGTHS if grid[key]["delta_recall"] >= -0.0003]
        strength = max(eligible, key=lambda key:grid[key]["delta_miou"])
        base.save(calibration_path, dict(identity=identity, strength=strength, grid=grid,
                                        n_calibration=len(calibration)))
    print("Locked residual strength", strength, flush=True)
    cached_rows=directory/"held_rows.json"
    if cached_rows.exists():
        saved_rows=base.json_file(cached_rows)
        if saved_rows["identity"] != identity or saved_rows["strength"] != strength:
            raise ValueError("Parallel held-out scores use another model or calibration")
        rows=saved_rows["rows"]
        if len(rows)!=len(held) or {r["id"] for r in rows}!={r.image_id for r in held}:
            raise ValueError("Incomplete parallel held-out scores")
    else:
        rows=paired_rows(held,parents,experts,lut,device,(strength,),
                         "[parent residual held-out evaluation]")[strength]
    _, _, _, historical, primary, smallest = base.study(False)
    report = base.assess(rows, primary, smallest, strength)
    report.update(format=FORMAT, **identity, n_fit=len(fit), n_calibration=len(calibration),
                  n_validation=len(held), strength=strength, rows=rows,
                  fit_per_expert=[s["fit_images"] for s in states],
                  ema_updates=[s["ema_updates"] for s in states],
                  widths=list(WIDTHS),correction_width=CORRECTION_WIDTH,editable_radius=RADIUS,
                  parameters_per_expert=sum(p.numel() for p in experts[0].parameters()),
                  seconds=perf_counter()-started,
                  runtime=dict(torch=str(torch.__version__), cuda=torch.version.cuda,
                               gpu=torch.cuda.get_device_name(device)))
    report["historical_parent_drift"] = {
        metric:dict(mean=float(np.mean([r["incumbent"][metric]-historical[r["id"]][metric] for r in rows])),
                    max_absolute=float(max(abs(r["incumbent"][metric]-historical[r["id"]][metric]) for r in rows)))
        for metric in ("iou", "recall")}
    for name, path in (("published_v1", base.TRIAL/"report.json"),):
        previous = base.json_file(path)
        lookup = {r["id"]:r for r in previous["rows"]}
        comparison = [dict(id=r["id"], incumbent=lookup[r["id"]]["refined"], refined=r["refined"]) for r in rows]
        report["comparison_with_"+name] = base.paired_head_metrics(comparison)
    # Retain every evaluated research model, including experiments that lose.
    # Published v1/v2 checkpoints and their export gates remain unchanged.
    base.save(directory/"experts.pt", dict(format=FORMAT, evaluated=True, passes_parent_gate=report["approved"],
                                           parent_sha256=parent_sha, heads=[s["head"] for s in states],
                                           strength=strength, split=stamp))
    base.save(directory/"report.json", report)
    with (directory/"training_history.csv").open("w", newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(("epoch", "expert0_training_loss", "expert1_training_loss"))
        writer.writerows((i+1,states[0]["history"][i],states[1]["history"][i]) for i in range(base.EPOCHS))
    print(json.dumps({k:v for k,v in report.items() if k!="rows"}, indent=2), flush=True)


def export(directory, data, images, output, device):
    if output.exists():
        raise FileExistsError(output)
    saved = torch.load(directory/"experts.pt", map_location="cpu", weights_only=True)
    if saved["format"] != FORMAT or not saved["evaluated"] or saved["strength"] not in base.STRENGTHS:
        raise ValueError("Expected an evaluated residual model")
    parents, parent_sha = base.parent_models(device)
    if saved["parent_sha256"] != parent_sha:
        raise ValueError("Wrong frozen parent")
    experts=[]
    if len(saved["heads"]) != 2:
        raise ValueError("Expected two residual experts")
    for state in saved["heads"]:
        model=make_model(device).eval()
        model.load_trainable_state(state)
        experts.append(model)
    lut=torch.from_numpy(base.YCBCR_VALID_LUT.reshape(-1)).to(device)
    records=base.hybrid.test_records(data,images)
    ids=[r.image_id for r in records]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate image IDs")
    output.parent.mkdir(parents=True,exist_ok=True)
    partial=output.with_name(output.name+".partial")
    with partial.open("x",encoding="utf-8",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(("ID","Predicted"))
        for record,rgb,scores in parent_fields(records,parents,device,"[parent residual export]"):
            mask=scores>=0
            points=editable(mask)
            delta=correction_points(experts,rgb,scores,points,lut,device)
            mask.ravel()[points]=votes(scores.ravel()[points],delta,saved["strength"])
            if mask.shape != (record.height,record.width):
                raise ValueError("Wrong native mask dimensions")
            writer.writerow((record.image_id,base.encode_rle(mask,"column")))
            stream.flush()
    os.replace(partial,output)
    print(f"Wrote {len(records)} parent-residual masks to {output}",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",type=Path,default=RUN)
    commands=parser.add_subparsers(dest="stage",required=True)
    commands.add_parser("prepare")
    fit=commands.add_parser("fit")
    fit.add_argument("--member",type=int,choices=(0,1),required=True)
    commands.add_parser("evaluate")
    predict=commands.add_parser("predict")
    predict.add_argument("--data",type=Path,default=base.hybrid.ROOT/"dataset")
    predict.add_argument("--images",type=Path)
    predict.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(min(4,torch.get_num_threads()))
    if args.stage=="prepare":
        prepare(args.run_dir)
        return
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("BF16-capable CUDA is required")
    device=torch.device("cuda")
    if args.stage=="fit":
        train_member(args.run_dir,args.member,device)
    elif args.stage=="evaluate":
        evaluate(args.run_dir,device)
    else:
        export(args.run_dir,args.data,args.images,args.output,device)


if __name__=="__main__":
    main()

