import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm


ROOT = Path(__file__).resolve().parent
REPO = ROOT / "checkpoints" / "DetectiveSAM"
REFERENCE = ROOT / "runs" / "small_boundary_trial_v1_1280" / "report.json"
WEIGHTS = {"detective_sam_sota": "detective_sam_sota.pth", "detective_sam": "model_epoch22_batch999_score1.1114.pth"}
THRESHOLD = 0.5


def native_mask(probability, size_wh):
    probability = np.asarray(probability, dtype=np.float32)
    if (probability.ndim != 2 or not probability.size or not np.isfinite(probability).all()
            or probability.min() < 0 or probability.max() > 1):
        raise ValueError("Expected a finite, two-dimensional probability map in [0, 1]")
    if probability.shape[::-1] != size_wh:
        probability = np.asarray(Image.fromarray(probability).resize(size_wh, Image.Resampling.BILINEAR))
    return (probability > THRESHOLD).astype(np.uint8)


def predict_image(runner, prepare_sample, path):
    with Image.open(path) as image:
        size_wh = image.size
    config = runner.config
    sample = prepare_sample(source_path=path, target_path=path, mask_path=None, img_size=config.img_size,
                            perturbation_type=config.perturbation_type, perturbation_intensity=config.perturbation_intensity)
    prediction = runner.predict_sample(sample, threshold=THRESHOLD)
    return native_mask(prediction.probability, size_wh)


def load_predictor(repo, checkpoint, device):
    repo = repo.resolve()
    required = (repo / "detectivesam_inference" / "runtime.py", repo / "checkpoints" / WEIGHTS[checkpoint],
                repo / "sam2configs" / "sam2.1_hiera_base_plus.pt")
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run setup_detective_sam.py --checkpoint {checkpoint} first.")
    sys.path.insert(0, str(repo))
    from detectivesam_inference.dataset import prepare_sample
    from detectivesam_inference.runtime import DetectiveSAMRunner

    runner = DetectiveSAMRunner(checkpoint_path=str(required[1]), device=device)
    print(f"DetectiveSAM: {checkpoint} | {runner.device} | {runner.config.img_size}px | {runner.config.perturbation_type}", flush=True)
    return lambda path: predict_image(runner, prepare_sample, path)


def prediction_inputs(data, images):
    if images is None:
        from localization.data import read_records

        return [(item.image_id, item.path, (item.height, item.width)) for item in read_records(data, "test")]
    extensions = {".webp", ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    paths = sorted(path for path in images.iterdir() if path.is_file() and path.suffix.lower() in extensions)
    if not paths or len({path.stem for path in paths}) != len(paths):
        raise ValueError(f"Expected a nonempty image directory with unique filename stems: {images}")
    return [(path.stem, path, None) for path in paths]


def export_csv(predict, inputs, output):
    from localization.data import encode_rle

    rows = []
    for image_id, path, shape in tqdm(inputs, desc="DetectiveSAM test"):
        mask = predict(path)
        if shape is not None and mask.shape != shape:
            raise ValueError(f"{image_id}: native mask {mask.shape} disagrees with manifest {shape}")
        rows.append((image_id, encode_rle(mask, "column")))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("ID", "Predicted"))
        writer.writerows(rows)
    print(f"Wrote {len(rows)} predictions to {output}")


def validation_inputs(data, limit):
    from localization.data import read_records

    archived = json.loads(REFERENCE.read_text(encoding="utf-8"))["rows"]
    reference = {row["id"]: row["incumbent"] for row in archived}
    if len(archived) != 500 or len(reference) != 500:
        raise ValueError("Expected exactly 500 distinct paired incumbent IDs")
    records = {item.image_id: item for item in read_records(data, "train") if item.image_id in reference}
    if records.keys() != reference.keys():
        raise ValueError("Training manifest does not cover the archived validation IDs")
    return [(records[key], reference[key]) for key in list(reference)[:limit]]


def native_scores(item, mask):
    from localization.data import decode_rle

    if mask.shape != (item.height, item.width):
        raise ValueError(f"{item.image_id}: native mask {mask.shape} disagrees with training manifest")
    truth = decode_rle(item.annotation, item.height, item.width)
    intersection = int(np.count_nonzero(mask & truth))
    union = int(np.count_nonzero(mask | truth))
    positives = int(np.count_nonzero(truth))
    return intersection / union if union else 1.0, intersection / positives if positives else float(not union)


def evaluate(predict, inputs):
    rows = []
    for item, incumbent in tqdm(inputs, desc="DetectiveSAM validation"):
        iou, recall = native_scores(item, predict(item.path))
        rows.append({"id": item.image_id, "iou": iou, "recall": recall, "incumbent": incumbent})
    delta = np.array([row["iou"] - row["incumbent"]["iou"] for row in rows])
    return {"images": len(rows), "miou": float(np.mean([row["iou"] for row in rows])),
            "recall": float(np.mean([row["recall"] for row in rows])),
            "incumbent_miou": float(np.mean([row["incumbent"]["iou"] for row in rows])), "delta_miou": float(delta.mean()),
            "wins_ties_losses": [int((delta > 0).sum()), int((delta == 0).sum()), int((delta < 0).sum())], "rows": rows}


def main():
    parser = argparse.ArgumentParser(description="Run the official DetectiveSAM checkpoint on single competition images.")
    modes = parser.add_subparsers(dest="mode", required=True)
    verify = modes.add_parser("verify", help="Run the author's CPU regression test on the bundled demo, not competition data.")
    validate = modes.add_parser("validate", help="Score the archived Small holdout at native resolution.")
    predict = modes.add_parser("predict", help="Write ID,Predicted without reading any training data.")
    for command in (verify, validate, predict):
        command.add_argument("--checkpoint", choices=tuple(WEIGHTS), default="detective_sam_sota")
        command.add_argument("--repo", type=Path, default=REPO, help="Local official code, configs and weights (offline).")
    for command in (validate, predict):
        command.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    validate.add_argument("--data", type=Path, default=ROOT / "dataset")
    validate.add_argument("--limit", type=int, metavar="N", help="Smoke test on the first N holdout IDs; default 500.")
    validate.add_argument("--output", type=Path, help="New report path; limited runs default to console only.")
    source = predict.add_mutually_exclusive_group()
    source.add_argument("--data", type=Path, default=ROOT / "dataset", help="Competition root with test.csv and test/images/.")
    source.add_argument("--images", type=Path, help="Flat folder of unseen images; no manifest or labels needed.")
    predict.add_argument("--output", type=Path, required=True, help="New submission CSV path; existing files are never replaced.")
    args = parser.parse_args()
    if args.mode == "verify":
        case = "test_sota_flux_demo_metrics" if args.checkpoint == "detective_sam_sota" else "test_baseline_banana_demo_metrics"
        if not (args.repo / "tests" / "test_regression.py").is_file():
            parser.error(f"Missing official regression test. Run setup_detective_sam.py --checkpoint {args.checkpoint} first.")
        subprocess.run([sys.executable, "-m", "pytest", "-q", f"tests/test_regression.py::{case}"], cwd=args.repo, check=True)
        return
    output = args.output
    if args.mode == "validate":
        if args.limit is not None and not 1 <= args.limit <= 500:
            parser.error("--limit must be between 1 and 500")
        if output is None and args.limit is None:
            output = ROOT / "runs" / args.checkpoint / "holdout500.json"
    if output is not None and output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    if args.mode == "predict":
        inputs = prediction_inputs(args.data, args.images)
        export_csv(load_predictor(args.repo, args.checkpoint, args.device), inputs, output)
    else:
        inputs = validation_inputs(args.data, args.limit)
        result = evaluate(load_predictor(args.repo, args.checkpoint, args.device), inputs)
        result.update(checkpoint=args.checkpoint, threshold=THRESHOLD, resize="native_bilinear_probability", device=args.device)
        print(json.dumps({key: value for key, value in result.items() if key != "rows"}, indent=2))
        if output is not None:
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open("x", encoding="utf-8") as stream:
                json.dump(result, stream, indent=2)
            print(f"Wrote paired results to {output}")


if __name__ == "__main__":
    main()