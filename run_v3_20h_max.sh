#!/usr/bin/env bash
# ==============================================================================
# Champion v3 Ultimate ~20-Hour Unattended Training & Auto-Submission Pipeline
# Hardware target: Healthy RTX 4090 (GPU 1, 24 GB VRAM)
# Safe for remote SSH disconnect when launched inside tmux:
#   tmux new -d -s v3_max 'bash /home/ti3/charlie/AIImage/run_v3_20h_max.sh'
# ==============================================================================
set -euo pipefail

ROOT="/home/ti3/charlie/AIImage"
cd "$ROOT"

export CUDA_VISIBLE_DEVICES=1
export XFORMERS_DISABLED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

mkdir -p "$ROOT/runs" "$ROOT/submissions" "/mnt/AIImage"
LOG_FILE="$ROOT/runs/v3_20h_schedule.log"
STAGE2_CACHE="/mnt/AIImage/champ_v3_stage2_cache"
STAGE2_DIR="$ROOT/runs/champ_v3_stage2_experts"
EVAL_REPORT="$STAGE2_DIR/eval500_report.json"

exec > >(tee -a "$LOG_FILE") 2>&1

banner() {
  echo ""
  echo "=============================================================================="
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
  echo "=============================================================================="
}

stage1_done() {
  local run_dir="$1"
  local target_epochs="$2"
  if [[ -f "$run_dir/best.pt" && -f "$run_dir/metrics.jsonl" ]]; then
    local done_ep
    done_ep=$(grep -c '^' "$run_dir/metrics.jsonl" || true)
    if (( done_ep >= target_epochs )); then
      return 0
    fi
  fi
  return 1
}

run_stage1() {
  local title="$1"
  local out_dir="$2"
  local target_epochs="$3"
  shift 3

  if stage1_done "$out_dir" "$target_epochs"; then
    banner "SKIP (already completed ${target_epochs} epochs): $title -> $out_dir"
    rm -f "$out_dir/last.pt"
    return 0
  fi

  banner "START: $title (target=${target_epochs} epochs) -> $out_dir"
  python3 champion_v3.py train-stage1 \
    --epochs "$target_epochs" \
    --output "$out_dir" \
    --resume \
    "$@"
  rm -f "$out_dir/last.pt"
  banner "DONE: $title"
}

verify_csv() {
  local csv_path="$1"
  python3 - "$csv_path" <<'PY'
import csv, sys
from pathlib import Path
from localization.data import read_records, decode_rle

csv.field_size_limit(2_147_483_647)
p = Path(sys.argv[1])
assert p.is_file(), f"Missing CSV: {p}"
te = read_records(Path("dataset"), "test")
rows = list(csv.DictReader(p.open(encoding="utf-8")))
assert len(rows) == len(te), f"Row count mismatch: {len(rows)} != {len(te)}"
empty = 0
for row, rec in zip(rows, te):
    assert row["ID"] == rec.image_id, f"ID mismatch: {row['ID']} != {rec.image_id}"
    m = decode_rle(row["Predicted"], rec.height, rec.width)
    if int(m.sum()) == 0:
        empty += 1
print(f"[CSV VERIFIED OK] {p} | rows={len(rows)} | size={p.stat().st_size/1e6:.2f}MB | empty_masks={empty}")
PY
}

banner "Champion v3 Ultimate 20h Schedule Started on GPU ${CUDA_VISIBLE_DEVICES}"
nvidia-smi --query-gpu=index,name,memory.used,memory.total,temperature.gpu,power.draw --format=csv

# ==============================================================================
# PHASE 1 (~5.0h remaining): Complete Fold-0 Heterogeneous Giant Pair
#   - Fold-0 DINOv2-ViT-L/14-reg4: 672px (6 ep, already done!) -> 896px (3 ep)
#   - Fold-0 ConvNeXt-V2-Large (198M): 640px (8 ep) -> 960px (3 ep)
# ==============================================================================

run_stage1 "Phase 1.1: Fold-0 DINOv2-L-Reg4 @ 672px" \
  "runs/champ_v3_dinoL_s672_f0" 6 \
  --arch dino_l_reg --image-size 672 --rank 16 --fold 0 \
  --batch-size 6 --accum 1 --lr 1.6e-4 --ema-decay 0.996 --workers 8 \
  --init-weights runs/champ_v2_dinoL_s784_f0/best.pt

run_stage1 "Phase 1.2: Fold-0 DINOv2-L-Reg4 @ 896px High-Res Polish" \
  "runs/champ_v3_dinoL_s896_f0" 3 \
  --arch dino_l_reg --image-size 896 --rank 16 --fold 0 \
  --batch-size 4 --accum 2 --lr 5e-5 --ema-decay 0.996 --workers 8 \
  --init-weights runs/champ_v3_dinoL_s672_f0/best.pt

run_stage1 "Phase 1.3: Fold-0 ConvNeXt-V2-Large (198M) @ 640px" \
  "runs/champ_v3_cnxL_s640_f0" 8 \
  --arch convnext_l --image-size 640 --fold 0 \
  --batch-size 6 --accum 1 --lr 2.2e-4 --ema-decay 0.996 --workers 8

run_stage1 "Phase 1.4: Fold-0 ConvNeXt-V2-Large (198M) @ 960px High-Res Polish" \
  "runs/champ_v3_cnxL_s960_f0" 3 \
  --arch convnext_l --image-size 960 --fold 0 \
  --batch-size 3 --accum 3 --lr 6e-5 --ema-decay 0.996 --workers 8 \
  --init-weights runs/champ_v3_cnxL_s640_f0/best.pt

# ==============================================================================
# PHASE 2 (~3.5h, ~8.5h cumulative): Wide 192x192 (r=28) Stage-2 Experts +
#   Full 500-Image Held-Out Calibration + Milestone Submission #1
# ==============================================================================

if [[ -f "$STAGE2_DIR/member3_ema.pt" ]]; then
  banner "SKIP Stage-2 cache & training (all 4 EMA members already exist in $STAGE2_DIR)"
else
  if [[ ! -f "$STAGE2_CACHE/cache_done.stamp" ]]; then
    banner "Phase 2.1: Caching 45,000 native 192x192 (r=28) parent crops to $STAGE2_CACHE"
    python3 champion_v3.py cache-stage2 \
      --stage1 \
        runs/champ_v3_dinoL_s896_f0/best.pt:784,896:0.54 \
        runs/champ_v3_cnxL_s960_f0/best.pt:832,960:0.46 \
      --cache-dir "$STAGE2_CACHE"
    touch "$STAGE2_CACHE/cache_done.stamp"
  fi

  banner "Phase 2.2: Training 4 Wide (192x192, r=28) Bayesian-LLR Stage-2 EMA Experts (24 epochs each)"
  python3 champion_v3.py train-stage2 \
    --cache-dir "$STAGE2_CACHE" \
    --output "$STAGE2_DIR" \
    --num-members 4 \
    --epochs 24 \
    --batch-size 24 \
    --lr 9e-4 \
    --workers 8 \
    --resume

  banner "Cleaning temporary Stage-2 .npy crop arrays to free /mnt space"
  rm -f "$STAGE2_CACHE"/*.npy
fi

if [[ ! -f "$EVAL_REPORT" ]]; then
  banner "Phase 2.3: Full 500-Image Held-Out Validation & Auto-Calibration"
  python3 champion_v3.py eval-all \
    --stage1 \
      runs/champ_v3_dinoL_s896_f0/best.pt:784,1008:0.54 \
      runs/champ_v3_cnxL_s960_f0/best.pt:832,1024:0.46 \
    --stage2-dir "$STAGE2_DIR" \
    --regimes clean smooth_grok hollow_ring \
    --report "$EVAL_REPORT"
fi

banner "Phase 2.4: Exporting Milestone CSV #1 (Fold-0 Heterogeneous Giant + 4 Stage-2 D4 Experts)"
python3 champion_v3.py predict \
  --data dataset \
  --stage1 \
    runs/champ_v3_dinoL_s896_f0/best.pt:784,1008:0.54 \
    runs/champ_v3_cnxL_s960_f0/best.pt:832,1024:0.46 \
  --stage2-dir "$STAGE2_DIR" \
  --auto-calibrate-from "$EVAL_REPORT" \
  --output submissions/champ_v3_milestone1_f0_web.csv
verify_csv "submissions/champ_v3_milestone1_f0_web.csv"

# ==============================================================================
# PHASE 3 (~7.2h, ~15.7h cumulative): Complete Fold-1 Heterogeneous Giant Pair
#   (Covers 100% of all 5,000 training images across both ViT & ConvNeXt!)
# ==============================================================================

run_stage1 "Phase 3.1: Fold-1 DINOv2-L-Reg4 @ 672px" \
  "runs/champ_v3_dinoL_s672_f1" 6 \
  --arch dino_l_reg --image-size 672 --rank 16 --fold 1 \
  --batch-size 6 --accum 1 --lr 1.6e-4 --ema-decay 0.996 --workers 8 \
  --init-weights runs/champ_v2_dinoL_s784_f1/best.pt

run_stage1 "Phase 3.2: Fold-1 DINOv2-L-Reg4 @ 896px High-Res Polish" \
  "runs/champ_v3_dinoL_s896_f1" 3 \
  --arch dino_l_reg --image-size 896 --rank 16 --fold 1 \
  --batch-size 4 --accum 2 --lr 5e-5 --ema-decay 0.996 --workers 8 \
  --init-weights runs/champ_v3_dinoL_s672_f1/best.pt

run_stage1 "Phase 3.3: Fold-1 ConvNeXt-V2-Large (198M) @ 640px" \
  "runs/champ_v3_cnxL_s640_f1" 8 \
  --arch convnext_l --image-size 640 --fold 1 \
  --batch-size 6 --accum 1 --lr 2.2e-4 --ema-decay 0.996 --workers 8

run_stage1 "Phase 3.4: Fold-1 ConvNeXt-V2-Large (198M) @ 960px High-Res Polish" \
  "runs/champ_v3_cnxL_s960_f1" 3 \
  --arch convnext_l --image-size 960 --fold 1 \
  --batch-size 3 --accum 3 --lr 6e-5 --ema-decay 0.996 --workers 8 \
  --init-weights runs/champ_v3_cnxL_s640_f1/best.pt

banner "Phase 3.5: Exporting Milestone CSV #2 (2-Fold 4-Model Giant Ensemble + 4 Stage-2 D4 Experts)"
python3 champion_v3.py predict \
  --data dataset \
  --stage1 \
    runs/champ_v3_dinoL_s896_f0/best.pt:784,1008:0.27 \
    runs/champ_v3_dinoL_s896_f1/best.pt:784,1008:0.27 \
    runs/champ_v3_cnxL_s960_f0/best.pt:832,1024:0.23 \
    runs/champ_v3_cnxL_s960_f1/best.pt:832,1024:0.23 \
  --stage2-dir "$STAGE2_DIR" \
  --auto-calibrate-from "$EVAL_REPORT" \
  --output submissions/champ_v3_2fold_dinoL_cnxL_4exp_web.csv
verify_csv "submissions/champ_v3_2fold_dinoL_cnxL_4exp_web.csv"

# ==============================================================================
# PHASE 4 (~3.5h, ~19.2h cumulative): Fold-2 DINOv2-L-Reg4 Diversity Boost +
#   Final Ultimate 5-Model Multi-Scale Submissions
# ==============================================================================

run_stage1 "Phase 4.1: Fold-2 DINOv2-L-Reg4 @ 672px" \
  "runs/champ_v3_dinoL_s672_f2" 6 \
  --arch dino_l_reg --image-size 672 --rank 16 --fold 2 \
  --batch-size 6 --accum 1 --lr 1.6e-4 --ema-decay 0.996 --workers 8 \
  --init-weights runs/champ_v2_dinoL_s784_f0/best.pt

run_stage1 "Phase 4.2: Fold-2 DINOv2-L-Reg4 @ 896px High-Res Polish" \
  "runs/champ_v3_dinoL_s896_f2" 3 \
  --arch dino_l_reg --image-size 896 --rank 16 --fold 2 \
  --batch-size 4 --accum 2 --lr 5e-5 --ema-decay 0.996 --workers 8 \
  --init-weights runs/champ_v3_dinoL_s672_f2/best.pt

banner "Phase 4.3: Exporting FINAL ULTIMATE Submissions (5 Giant Stage-1 Models + 4 Wide D4 Stage-2 Experts)"
python3 champion_v3.py predict \
  --data dataset \
  --stage1 \
    runs/champ_v3_dinoL_s896_f0/best.pt:784,1008:0.18 \
    runs/champ_v3_dinoL_s896_f1/best.pt:784,1008:0.18 \
    runs/champ_v3_dinoL_s896_f2/best.pt:784,1008:0.18 \
    runs/champ_v3_cnxL_s960_f0/best.pt:832,1024:0.23 \
    runs/champ_v3_cnxL_s960_f1/best.pt:832,1024:0.23 \
  --stage2-dir "$STAGE2_DIR" \
  --auto-calibrate-from "$EVAL_REPORT" \
  --output submissions/champ_v3_ULTIMATE_5model_4exp_web.csv
verify_csv "submissions/champ_v3_ULTIMATE_5model_4exp_web.csv"

python3 champion_v3.py predict \
  --data dataset \
  --stage1 \
    runs/champ_v3_dinoL_s896_f0/best.pt:784,1008:0.18 \
    runs/champ_v3_dinoL_s896_f1/best.pt:784,1008:0.18 \
    runs/champ_v3_dinoL_s896_f2/best.pt:784,1008:0.18 \
    runs/champ_v3_cnxL_s960_f0/best.pt:832,1024:0.23 \
    runs/champ_v3_cnxL_s960_f1/best.pt:832,1024:0.23 \
  --stage2-dir "$STAGE2_DIR" \
  --auto-calibrate-from "$EVAL_REPORT" \
  --threshold-offset -0.15 \
  --output submissions/champ_v3_ULTIMATE_recall_boost_web.csv
verify_csv "submissions/champ_v3_ULTIMATE_recall_boost_web.csv"

banner "ALL 20-HOUR CHAMPION V3 ULTIMATE STAGES & SUBMISSIONS COMPLETED SUCCESSFULLY!"
ls -lh submissions/champ_v3_*.csv
