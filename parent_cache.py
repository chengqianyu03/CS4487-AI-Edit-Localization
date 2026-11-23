"""Frozen-parent crop cache used by the 32-pixel wide residual model.

The legacy cache format and directory are retained to preserve existing
split/checkpoint identities. This module contains no trainable expert model.
"""
import argparse
from pathlib import Path
import numpy as np
import torch
import native_multiscale_expert as base

FORMAT = "cityu-parent-conditioned-residual-v3"
RUN = base.hybrid.RUNS / "native_parent_residual_v3"


def prepare(directory):
    fit, calibration, held, *_ = base.study(False)
    parent_sha = base.digest(base.contour.TRIAL / "context.pt")
    manifest = dict(format=FORMAT, parent_sha256=parent_sha, seed=base.SEED,
                    patches=base.PATCHES, side=base.SIDE, margin=base.MARGIN,
                    radius=base.RADIUS, epochs=base.EPOCHS, batch=base.BATCH,
                    fit=[r.image_id for r in fit],
                    calibration=[r.image_id for r in calibration],
                    validation=[r.image_id for r in held],
                    loss="BCE + 0.25 Dice on final parent-plus-correction logits; 0.15 boundary BCE",
                    optimizer=dict(name="AdamW", lr=0.0009, weight_decay=0.003,
                                   eta_min=0.00004, ema=0.995, clip_grad=2.0))
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "split.json"
    if path.exists():
        if base.json_file(path) != manifest:
            raise ValueError("A different parent, split, architecture or recipe already occupies this run")
    else:
        base.save(path, manifest)
    source = base.hybrid.RUNS / "native_multiscale_expert_boundary_v2"
    rgb = directory / "native_uint8.npy"
    def compatible_rgb_cache(folder):
        previous = base.json_file(folder / "split.json")
        return (all(previous[key] == manifest[key] for key in
                    ("fit", "calibration", "validation", "patches", "side", "epochs"))
                and base.json_file(folder / "cache_progress.json")["images"] == len(fit))
    if not rgb.exists():
        if (source / "cache_progress.json").exists() and compatible_rgb_cache(source):
            rgb.symlink_to((source / "native_uint8.npy").resolve())
        else:
            base.training_cache(directory, fit, base.digest(directory / "split.json"))
    if rgb.is_symlink():
        if not compatible_rgb_cache(rgb.resolve().parent):
            raise ValueError("Reused RGB cache has another split or crop recipe")
    else:
        progress = base.json_file(directory / "cache_progress.json")
        if progress["images"] != len(fit) or progress["split"] != base.digest(directory / "split.json"):
            raise ValueError("RGB cache is incomplete or belongs to another split")
    shape = (len(fit) * base.PATCHES, base.SIDE, base.SIDE)
    for name, dtype in (("parent_logits.npy", np.float32), ("parent_band.npy", np.uint8)):
        path = directory / name
        if not path.exists():
            data = np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)
            data.flush()
            del data
        else:
            data = np.load(path, mmap_mode="r")
            if data.shape != shape or data.dtype != dtype:
                raise ValueError("Parent cache shape or type differs")
            del data
    return fit, calibration, held, base.digest(directory / "split.json")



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



def cache_worker(directory, worker, workers, device):
    fit, _, _, stamp = prepare(directory)
    checkpoint = directory / f"cache_worker{worker}.json"
    progress = base.json_file(checkpoint) if checkpoint.exists() else dict(split=stamp, workers=workers, completed=[])
    if progress["split"] != stamp or progress["workers"] != workers:
        raise ValueError("Cache resume metadata differs")
    completed = set(progress["completed"])
    indices = [i for i in range(len(fit)) if (i // workers + i % workers) % workers == worker and i not in completed]
    if not indices:
        print("Parent cache already complete", worker, flush=True)
        return
    parents, parent_sha = base.parent_models(device)
    if parent_sha != base.json_file(directory / "split.json")["parent_sha256"]:
        raise ValueError("Parent changed")
    lookup = {fit[i].image_id:i for i in indices}
    data = np.load(directory / "native_uint8.npy", mmap_mode="r")
    logits = np.load(directory / "parent_logits.npy", mmap_mode="r+")
    bands = np.load(directory / "parent_band.npy", mmap_mode="r+")
    def checkpoint_progress():
        logits.flush()
        bands.flush()
        base.save(checkpoint, dict(split=stamp, workers=workers, completed=sorted(completed)))
    for record, _, scores in parent_fields([fit[i] for i in indices], parents, device, f"[parent cache worker {worker}]"):
        index = lookup[record.image_id]
        record = fit[index]
        patches, positions = base.patches(record, np.random.default_rng(base.SEED + index), return_positions=True)
        start = index * base.PATCHES
        if not np.array_equal(patches, data[start:start + base.PATCHES]):
            raise ValueError(f"Parent and RGB crop alignment differs: {record.image_id}")
        band = np.zeros(scores.shape, dtype=np.uint8)
        band.ravel()[base.editable(scores >= 0)] = 1
        for offset, (top, left) in enumerate(positions):
            axes = base.crop_axes(scores.shape, top, left, base.SIDE, base.SIDE)
            logits[start + offset] = scores[np.ix_(*axes)]
            bands[start + offset] = band[np.ix_(*axes)]
        completed.add(index)
        if len(completed) % 16 == 0:
            checkpoint_progress()
    checkpoint_progress()
    print("Completed parent cache", worker, len(completed), flush=True)



def complete_cache(directory, fit, stamp, workers=4):
    complete = set()
    for worker in range(workers):
        saved = base.json_file(directory / f"cache_worker{worker}.json")
        if saved["split"] != stamp or saved["workers"] != workers:
            raise ValueError("Incompatible completed cache")
        subset = set(saved["completed"])
        if complete & subset:
            raise ValueError("Duplicate cache ownership")
        complete |= subset
    if complete != set(range(len(fit))):
        raise ValueError("Parent cache is not complete")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("prepare","cache"))
    parser.add_argument("--worker",type=int,choices=(0,1,2,3))
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    torch.set_num_threads(min(4,torch.get_num_threads()))
    if args.stage=="prepare":
        prepare(RUN)
    else:
        if args.worker is None: parser.error("cache requires --worker")
        if not torch.cuda.is_available(): parser.error("CUDA is required")
        cache_worker(RUN,args.worker,args.workers,torch.device("cuda"))

if __name__=="__main__":
    main()
