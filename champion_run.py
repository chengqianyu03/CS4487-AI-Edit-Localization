"""Champion Sub-Pixel BOX + Multi-Capacity K-Fold DINOv2 (Small/Base-Reg/Large-Reg) Pipeline."""

from __future__ import annotations

import ctypes
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


def set_keep_awake(enable: bool) -> None:
    if sys.platform != "win32":
        return
    try:
        flags = (ES_CONTINUOUS | ES_SYSTEM_REQUIRED) if enable else ES_CONTINUOUS
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:
        pass


def banner(msg: str, log_file: Path) -> None:
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"\n{'=' * 78}\n[{stamp}] {msg}\n{'=' * 78}"
    print(line, flush=True)
    with log_file.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def run_step(name: str, cmd: list[str], cwd: Path, log_file: Path) -> None:
    banner(f"START: {name}\nCMD: {' '.join(cmd)}", log_file)
    t0 = time.perf_counter()
    result = subprocess.run(cmd, cwd=str(cwd))
    elapsed_min = (time.perf_counter() - t0) / 60.0
    if result.returncode != 0:
        banner(f"FAILED: {name} (exit code {result.returncode} after {elapsed_min:.1f} min)", log_file)
        sys.exit(result.returncode)
    banner(f"FINISHED: {name} in {elapsed_min:.1f} min", log_file)


def stage_done(run_dir: Path, target_epochs: int) -> bool:
    metrics = run_dir / "metrics.jsonl"
    best = run_dir / "best.pt"
    if not (metrics.is_file() and best.is_file()):
        return False
    lines = [ln for ln in metrics.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return len(lines) >= target_epochs


def cleanup_stage_last(run_dir: Path, log_file: Path) -> None:
    for name in ("last.pt", "last.tmp", "best.tmp"):
        p = run_dir / name
        if p.is_file():
            try:
                p.unlink()
                banner(f"Cleaned temporary resume file: {p.name} in {run_dir.name}", log_file)
            except OSError:
                pass


def main() -> None:
    root = Path(__file__).resolve().parent
    py = sys.executable
    runs_dir = root / "runs"
    sub_dir = root / "submissions"
    runs_dir.mkdir(parents=True, exist_ok=True)
    sub_dir.mkdir(parents=True, exist_ok=True)
    log_file = runs_dir / "champion_schedule.log"

    v1_s784 = runs_dir / "adn_dinov2_s_s784_aug-light_r8_ema" / "best.pt"
    pro_s784 = runs_dir / "adn_pro_s_s784_aug-strong_r16_full5k_ema" / "best.pt"

    # Run directories
    s_box_f0 = runs_dir / "adn_dinov2_s_s784_box_f0_ema"
    b_448_f1 = runs_dir / "adn_clean_b_s448_box_f1_ema"
    b_784_f1 = runs_dir / "adn_clean_b_s784_box_f1_ema"
    l_448_f2 = runs_dir / "adn_clean_l_s448_box_f2_ema"
    l_672_f2 = runs_dir / "adn_clean_l_s672_box_f2_ema"

    # Submission CSVs generated automatically as each milestone finishes
    csv_step0 = sub_dir / "step0_zero_train_bicubic_logit_672_784_896_snap_web.csv"
    csv_step1 = sub_dir / "step1_subpixel_box_s784_plus_proS_672_784_896_snap_web.csv"
    csv_step2 = sub_dir / "step2_cv2fold_Base86M_f1_plus_Small_f0_ms3_snap_web.csv"
    csv_step3 = sub_dir / "step3_FINAL_cv3fold_Large304M_Base86M_Small23M_ms3_snap_web.csv"

    set_keep_awake(True)
    banner("Champion Sub-Pixel BOX + 3-Fold Small/Base/Large Pipeline Started", log_file)
    try:
        # -------- STEP 0: Instant Zero-Training Boost (~16 min) --------
        if not csv_step0.is_file() and v1_s784.is_file():
            cmd0 = [
                py, "run.py", "predict",
                "--weights", str(v1_s784),
            ]
            if pro_s784.is_file():
                cmd0.extend(["--extra-weights", str(pro_s784), "--model-weights", "0.65", "0.35"])
            cmd0.extend([
                "--tta-scales", "672", "784", "896",
                "--tta-flip",
                "--edge-snap", "0.15",
                "--threshold", "0.42",
                "--output-csv", str(csv_step0),
                "--rle-order", "column",
                "--submission-format", "web",
            ])
            run_step("Step 0: Zero-Training Bicubic Logit + 672/784/896 + Native EdgeSnap", cmd0, root, log_file)

        # -------- STEP 1: Sub-Pixel BOX Warm-Start Polish of Fold-0 DINOv2-Small (~40 min) --------
        if stage_done(s_box_f0, 2):
            banner(f"SKIP Step 1 (already completed 2 epochs at {s_box_f0})", log_file)
            cleanup_stage_last(s_box_f0, log_file)
        else:
            if not (s_box_f0 / "last.pt").is_file() and s_box_f0.is_dir():
                for f in s_box_f0.iterdir():
                    if f.is_file():
                        f.unlink()
            cmd1 = [
                py, "run.py", "train",
                "--model", "adn_dinov2_s",
                "--rank", "8",
                "--image-size", "784",
                "--batch-size", "4",
                "--lr", "5e-5",
                "--cosine-lr",
                "--augmentation", "light",
                "--val-fraction", "0.1",
                "--fold", "0",
                "--workers", "0",
                "--epochs", "2",
                "--output", str(s_box_f0),
            ]
            if (s_box_f0 / "last.pt").is_file():
                cmd1.extend(["--resume", str(s_box_f0 / "last.pt")])
            else:
                cmd1.extend(["--init-weights", str(v1_s784)])
            run_step("Step 1: Sub-Pixel BOX Polish Fold-0 DINOv2-Small @ 784 (2 Epochs)", cmd1, root, log_file)
            cleanup_stage_last(s_box_f0, log_file)

        if not csv_step1.is_file():
            cmd1p = [
                py, "run.py", "predict",
                "--weights", str(s_box_f0 / "best.pt"),
            ]
            if pro_s784.is_file():
                cmd1p.extend(["--extra-weights", str(pro_s784), "--model-weights", "0.70", "0.30"])
            cmd1p.extend([
                "--tta-scales", "672", "784", "896",
                "--tta-flip",
                "--edge-snap", "0.15",
                "--threshold", "0.42",
                "--output-csv", str(csv_step1),
                "--rle-order", "column",
                "--submission-format", "web",
            ])
            run_step("Step 1 Submit: Sub-Pixel BOX Polished DINOv2-Small CSV", cmd1p, root, log_file)

        # -------- STEP 2: Fold-1 Clean DINOv2-Base-Reg (86M) --------
        if stage_done(b_448_f1, 10):
            banner(f"SKIP Step 2A (already completed 10 epochs at {b_448_f1})", log_file)
            cleanup_stage_last(b_448_f1, log_file)
        else:
            if not (b_448_f1 / "last.pt").is_file() and b_448_f1.is_dir():
                for f in b_448_f1.iterdir():
                    if f.is_file():
                        f.unlink()
            cmd2a = [
                py, "run.py", "train",
                "--model", "adn_clean_b",
                "--rank", "12",
                "--image-size", "448",
                "--batch-size", "6",
                "--lr", "3e-4",
                "--augmentation", "light",
                "--val-fraction", "0.05",
                "--fold", "1",
                "--workers", "0",
                "--epochs", "10",
                "--output", str(b_448_f1),
            ]
            if (b_448_f1 / "last.pt").is_file():
                cmd2a.extend(["--resume", str(b_448_f1 / "last.pt")])
            run_step("Step 2A: Fold-1 Clean DINOv2-Base-Reg (86M) @ 448 (10 Epochs)", cmd2a, root, log_file)
            cleanup_stage_last(b_448_f1, log_file)

        if stage_done(b_784_f1, 3):
            banner(f"SKIP Step 2B (already completed 3 epochs at {b_784_f1})", log_file)
            cleanup_stage_last(b_784_f1, log_file)
        else:
            if not (b_784_f1 / "last.pt").is_file() and b_784_f1.is_dir():
                for f in b_784_f1.iterdir():
                    if f.is_file():
                        f.unlink()
            cmd2b = [
                py, "run.py", "train",
                "--model", "adn_clean_b",
                "--rank", "12",
                "--image-size", "784",
                "--batch-size", "3",
                "--lr", "8e-5",
                "--cosine-lr",
                "--augmentation", "light",
                "--val-fraction", "0.05",
                "--fold", "1",
                "--workers", "0",
                "--epochs", "3",
                "--output", str(b_784_f1),
            ]
            if (b_784_f1 / "last.pt").is_file():
                cmd2b.extend(["--resume", str(b_784_f1 / "last.pt")])
            else:
                cmd2b.extend(["--init-weights", str(b_448_f1 / "best.pt")])
            run_step("Step 2B: Fold-1 Clean DINOv2-Base-Reg (86M) @ 784 (3 Epochs)", cmd2b, root, log_file)
            cleanup_stage_last(b_784_f1, log_file)

        if not csv_step2.is_file():
            extra_s2 = [str(s_box_f0 / "best.pt"), str(v1_s784)]
            weights_s2 = ["0.45", "0.30", "0.25"]
            if pro_s784.is_file():
                extra_s2.append(str(pro_s784))
                weights_s2 = ["0.45", "0.25", "0.15", "0.15"]
            run_step(
                "Step 2 Submit: 2-Fold CV Ensemble (Base-86M Fold1 + Small-BOX Fold0 + ProS)",
                [
                    py, "run.py", "predict",
                    "--weights", str(b_784_f1 / "best.pt"),
                    "--extra-weights", *extra_s2,
                    "--model-weights", *weights_s2,
                    "--tta-scales", "672", "784",
                    "--tta-flip",
                    "--edge-snap", "0.15",
                    "--threshold", "0.50",
                    "--output-csv", str(csv_step2),
                    "--rle-order", "column",
                    "--submission-format", "web",
                ],
                root, log_file,
            )

        # -------- STEP 3: Fold-2 Clean DINOv2-Large-Reg (304M) --------
        if stage_done(l_448_f2, 8):
            banner(f"SKIP Step 3A (already completed 8 epochs at {l_448_f2})", log_file)
            cleanup_stage_last(l_448_f2, log_file)
        else:
            if not (l_448_f2 / "last.pt").is_file() and l_448_f2.is_dir():
                for f in l_448_f2.iterdir():
                    if f.is_file():
                        f.unlink()
            cmd3a = [
                py, "run.py", "train",
                "--model", "adn_clean_l",
                "--rank", "12",
                "--image-size", "448",
                "--batch-size", "4",
                "--lr", "2.5e-4",
                "--augmentation", "light",
                "--val-fraction", "0.05",
                "--fold", "2",
                "--workers", "0",
                "--epochs", "8",
                "--output", str(l_448_f2),
            ]
            if (l_448_f2 / "last.pt").is_file():
                cmd3a.extend(["--resume", str(l_448_f2 / "last.pt")])
            run_step("Step 3A: Fold-2 Clean DINOv2-Large-Reg (304M) @ 448 (8 Epochs)", cmd3a, root, log_file)
            cleanup_stage_last(l_448_f2, log_file)

        if stage_done(l_672_f2, 3):
            banner(f"SKIP Step 3B (already completed 3 epochs at {l_672_f2})", log_file)
            cleanup_stage_last(l_672_f2, log_file)
        else:
            if not (l_672_f2 / "last.pt").is_file() and l_672_f2.is_dir():
                for f in l_672_f2.iterdir():
                    if f.is_file():
                        f.unlink()
            cmd3b = [
                py, "run.py", "train",
                "--model", "adn_clean_l",
                "--rank", "12",
                "--image-size", "672",
                "--batch-size", "2",
                "--lr", "7e-5",
                "--cosine-lr",
                "--augmentation", "light",
                "--val-fraction", "0.05",
                "--fold", "2",
                "--workers", "0",
                "--epochs", "3",
                "--output", str(l_672_f2),
            ]
            if (l_672_f2 / "last.pt").is_file():
                cmd3b.extend(["--resume", str(l_672_f2 / "last.pt")])
            else:
                cmd3b.extend(["--init-weights", str(l_448_f2 / "best.pt")])
            run_step("Step 3B: Fold-2 Clean DINOv2-Large-Reg (304M) @ 672 (3 Epochs)", cmd3b, root, log_file)
            cleanup_stage_last(l_672_f2, log_file)

        if not csv_step3.is_file():
            extra_s3 = [str(b_784_f1 / "best.pt"), str(s_box_f0 / "best.pt"), str(v1_s784)]
            weights_s3 = ["0.45", "0.35", "0.10", "0.10"]
            if pro_s784.is_file():
                extra_s3.append(str(pro_s784))
                weights_s3 = ["0.42", "0.33", "0.11", "0.07", "0.07"]
            run_step(
                "Step 3 FINAL Submit: 3-Fold Multi-Capacity Champion Ensemble (Large-304M + Base-86M + Small-23M)",
                [
                    py, "run.py", "predict",
                    "--weights", str(l_672_f2 / "best.pt"),
                    "--extra-weights", *extra_s3,
                    "--model-weights", *weights_s3,
                    "--tta-scales", "672", "784",
                    "--tta-flip",
                    "--edge-snap", "0.15",
                    "--threshold", "0.50",
                    "--output-csv", str(csv_step3),
                    "--rle-order", "column",
                    "--submission-format", "web",
                ],
                root, log_file,
            )

        banner(
            "ALL CHAMPION TASKS COMPLETED!\n"
            f"0) Instant Zero-Train Boost : {csv_step0}\n"
            f"1) SubPixel-BOX Small       : {csv_step1}\n"
            f"2) 2-Fold Base+Small        : {csv_step2}\n"
            f"3) 3-Fold Large+Base+Small  : {csv_step3}",
            log_file,
        )
    finally:
        set_keep_awake(False)


if __name__ == "__main__":
    main()
