# Champion v3 (Latest Best) & Champion v2 Models

## Latest Best Model: Champion v3 (`champion_v3.py` & `test.ipynb`)

- **Architecture**:
  - **Stage-1 Heterogeneous Giant Ensemble**: `ChampionV3DinoReg` (`DINOv2-ViT-L/14-reg4` + Rank-16 Attn/MLP LoRA @ `784, 1008`) + `ChampionV3ConvNeXt` (`ConvNeXt-V2-Large` 198M FPN @ `832, 1024`) with **8-channel Physics Bayesian LLR Forensics** (`localization/forensics_v3.py`).
  - **Stage-2 Wide Native Refiner**: `4 × WideRobustResidualExpert` (`192×192` crops, `r=28` band, `8× D4` dihedral TTA, 20 native channels) + automatic Champion v2 JPEG specialist fallback when `has_gamut=False`.
- **500-Image Held-Out Validation (`runs/champ_v3_stage2_experts/eval500_report.json`)**:
  - **Clean lossless WebP**: `mIoU = 0.99462`, `mRecall = 0.99699`
  - **Smooth-Block Grok JPEG composite**: `mIoU = 0.99543`, `mRecall = 0.99622`
- **Submission CSV**: `submissions/champ_v3_giant_4exp_web.csv`
- **Standalone Evaluation Notebook**: `test.ipynb` (pairs with the single-file offline bundle `model.pth` for reserved hidden-test evaluation).
- **CLI Inference**:
  ```bash
  CUDA_VISIBLE_DEVICES=0 python3 champion_v3.py predict \
    --images /path/to/TA_hidden_images \
    --stage1 \
      runs/champ_v3_dinoL_s896_f0/best.pt:784,1008:0.54 \
      runs/champ_v3_cnxL_s960_f0/best.pt:832,1024:0.46 \
    --stage2-dir runs/champ_v3_stage2_experts \
    --auto-calibrate-from runs/champ_v3_stage2_experts/eval500_report.json \
    --output submissions/champ_v3_hidden.csv
  ```

---

## Champion v3: Final Submission Model (`test.ipynb` + `champion_v3.py`)

## Final Champion v3 Model Overview

- **Architecture**:
  - **Stage-1 Heterogeneous Giant Ensemble**: `ChampionV3DinoReg` (`DINOv2-ViT-L/14-reg4` + Rank-16 Attn/MLP LoRA @ `784, 1008`) + `ChampionV3ConvNeXt` (`ConvNeXt-V2-Large` 198M FPN @ `832, 1024`) with **8-channel Physics Bayesian LLR Forensics** (`localization/forensics_v3.py`).
  - **Stage-2 Wide Native Refiner**: `4 × WideRobustResidualExpert` (`192×192` crops, `r=28` band, `8× D4` dihedral TTA, 20 native channels) + automatic JPEG specialist routing when `has_gamut=False`.
- **500-Image Held-Out Validation (`runs/champ_v3_stage2_experts/eval500_report.json`)**:
  - **Clean lossless WebP**: `mIoU = 0.99462`, `mRecall = 0.99699`
  - **Smooth-Block Grok JPEG composite**: `mIoU = 0.99543`, `mRecall = 0.99622`
- **Public Test Submission CSV**: `submissions/champ_v3_giant_4exp_web.csv`
- **Standalone Evaluation Notebook**: `test.ipynb` (self-contained 100% offline notebook paired with the consolidated `model.pth` bundle for evaluation on the reserved test set).
- **Repository CLI Inference** (all checkpoints included in Git under `<45 MB` shards; automatically reassembled in memory without Git LFS):
  ```bash
  CUDA_VISIBLE_DEVICES=0 python3 champion_v3.py predict \
    --images /path/to/TA_hidden_images \
    --stage1 \
      runs/champ_v3_dinoL_s896_f0/best.pt:784,1008:0.54 \
      runs/champ_v3_cnxL_s960_f0/best.pt:832,1024:0.46 \
    --stage2-dir runs/champ_v3_stage2_experts \
    --auto-calibrate-from runs/champ_v3_stage2_experts/eval500_report.json \
    --output submissions/champ_v3_hidden.csv
  ```

---

## Earlier Champion v2 Models (`champion_v2.py`)

## Leaderboard Models Summary (本分支包含两套最优模型配置)

This branch includes **both** of Group 29's top-performing `champion_v2.py` model
configurations, their trained checkpoints (stored as ordinary Git files `<45 MB`
each — no Git LFS required), and their corresponding 500-image public test
submissions:

| Variant | Leaderboard Rank | Stage-1 Coarse Backbone(s) | Stage-2 Native Refiner | Trainable / Total Params | Self-Trained Checkpoint Size | Included Submission CSV |
| --- | --- | --- | --- | ---: | ---: | --- |
| **With `ConvNeXt-V2-Base`** (`--preset 2nd-with-convnext`) | **2nd Place (第二名模型，综合表现更优)** | 2-Fold `ChampionDinoReg` (`DINOv2-ViT-L/14-reg4` + Rank-16 Attn/MLP LoRA @ 672/784) **+** `ChampionConvNeXtV2` (`ConvNeXt-V2-Base` FPN @ 768/960) | `2 × RobustParentResidualExpert` (24px band, 4x dihedral TTA) | 115.03M / 419.40M | **276 MB** (`96 MB` + `180 MB` in 5 Git shards) | `submissions/champion_v2_5k_ensemble_web.csv` |
| **Without `ConvNeXt-V2-Base`** (`--preset 3rd-no-convnext`) | **3rd Place (第三名模型，轻量精简版)** | 2-Fold `ChampionDinoReg` (`DINOv2-ViT-L/14-reg4` + Rank-16 Attn/MLP LoRA @ 672/784) *(drops `ConvNeXt-V2-Base`)* | `2 × RobustParentResidualExpert` (24px band, 4x dihedral TTA) | 24.83M / 329.20M | **96 MB** (`37 MB × 2` + `11 MB × 2`) | `submissions/champion_v2_dinoL_only_5k_web.csv` |

- **2nd-Place Model (`2nd-with-convnext`, 带 `ConvNeXt-V2-Base`) — Recommended Best Model**:
  Combines heterogeneous Transformer (`DINOv2-ViT-L/14-reg4` with Rank-16 LoRA)
  and hierarchical pure-CNN (`ConvNeXt-V2-Base` `1/4..1/32` FPN) Stage-1 coarse
  predictors before Stage-2 native residual refinement. Achieves **better
  leaderboard generalization (2nd Place)**. Its `ConvNeXt-V2-Base` EMA checkpoint
  is stored in `runs/champ_v2_cnxB_s896_f0/best.pt.part00..04` (`<=45 MB` per
  file) and is automatically reassembled and SHA-256 verified in memory by
  `champion_v2.py` with zero manual steps.
- **3rd-Place Model (`3rd-no-convnext`, 不带 `ConvNeXt-V2-Base`) — Lightweight Variant**:
  Uses only the 2-Fold `DINOv2-ViT-L/14-reg4` LoRA checkpoints plus the two
  Stage-2 native residual experts, reducing self-trained weights to **96 MB**
  (`24.83M` trainable parameters) and achieving **3rd Place** on the leaderboard.

---

## Champion v2 Architecture Overview (`champion_v2.py`)

`champion_v2.py` replaces the 6-stage legacy pipeline (eliminating the redundant
74.3M-parameter `DetectiveSAM` stage plus 4 intermediate MLP/CNN stages) with a
clean, JPEG-safe, Grok-aware **2-stage architecture**:

1. **Calibrated 6-Channel Native Forensics (`localization/forensics.py`)**:
   - Uses `YCBCR_UNION_LUT` (union of JFIF float and `libjpeg-turbo` integer
     fixed-point YCbCr tables) so JPEG-compressed images produce **0.000% false
     gamut triggers**.
   - Automatically detects gamut-absent / JPEG images (`has_gamut = 0`) and sets
     both `inv_box = 0` and `obs_box = 0` (fixing the legacy `mIoU = 0.0000`
     JPEG failure caused by `unc_box = 1, inv_box = 0`), while preserving a
     native-resolution Laplacian high-frequency channel (`native_hf_box`) and a
     floor-subtracted boosted gamut channel (`boosted_presence`) for diffuse
     `~4%–15%` Grok-resized edits.
2. **Stage-1 Multi-Backbone 4-Regime Coarse Ensemble (`localization/models/champion.py`)**:
   - **2-Fold `ChampionDinoReg` (`DINOv2-ViT-L/14-reg4` + rank-16 Attn/MLP LoRA +
     Bayar constrained conv + SRM + 9-ch FiLM cues)** trained across all 5,000
     images (`518 -> 784` polish) under 4 simulated regimes (Clean WebP,
     Grok-Resized JPEG composite, Grok-Same JPEG composite, Whole-Image JPEG).
   - **`ChampionConvNeXtV2` (`ConvNeXt-V2-Base` hierarchical `1/4..1/32` FPN +
     Bayar + SRM + dilated forensic pyramid)** trained at `640 -> 896` polish
     *(included in the **2nd-Place** model; omitted in the **3rd-Place** compact
     model)*.
3. **Stage-2 Regime-Aware Native Refiner (`RobustParentResidualExpert`)**:
   - Two 20-epoch EMA native-pixel U-Net residual experts (`48/80/112/160` with
     `GroupNorm + SE` and dilated bottleneck, 18 native channels) evaluated with
     4x dihedral TTA within a 24-pixel contour band on gamut-present images and
     automatically bypassed (`strength_nogamut = 0.0`) on JPEG / gamut-absent
     images.

### Held-out 500-image 4-regime validation comparison (Fold-0 models only)

| Regime (500 shared validation images) | Legacy 0.97403 (`v1`) mIoU / mRecall | Minh `r32_v4` (0.97530) mIoU / mRecall | **Champion v2 (Fold-0)** mIoU / mRecall |
| --- | ---: | ---: | ---: |
| **Clean lossless WebP** | 0.98845 / 0.99344 | 0.99211 / 0.99567 | **0.99296 / 0.99679** |
| **Grok Resized-JPEG composite** | 0.86332 / 0.88292 | — | **0.98539 / 0.99095** |
| **Grok Same-Size JPEG composite** | 0.00000 / 0.00000 | — | **0.80195 / 0.86272** |
| **Whole-image JPEG (Q=90, 4:2:0)** | 0.00000 / 0.00000 | 0.00000 / 0.00000 | **0.79754 / 0.84876** |

### Champion v2 Prediction Commands

#### A. 2nd-Place Model (Best Overall — With `ConvNeXt-V2-Base`)

Public test set (`dataset/test.csv`):

```bash
CUDA_VISIBLE_DEVICES=0 python3 champion_v2.py predict \
  --preset 2nd-with-convnext \
  --data dataset \
  --output submissions/repro_2nd_place_with_convnext.csv
```

Flat TA hidden-test image folder (supports `.webp`, `.png`, `.jpg`, `.jpeg` automatically without `test.csv`):

```bash
CUDA_VISIBLE_DEVICES=0 python3 champion_v2.py predict \
  --preset 2nd-with-convnext \
  --images /path/to/TA_hidden_images \
  --output submissions/hidden_2nd_place_with_convnext.csv
```

*(Equivalent explicit `--stage1` flags:
`--stage1 runs/champ_v2_dinoL_s784_f0/best.pt:672,784:0.34,0.46 runs/champ_v2_dinoL_s784_f1/best.pt:672,784:0.34,0.46 runs/champ_v2_cnxB_s896_f0/best.pt:768,960:0.32,0.08 --stage2-dir runs/champ_v2_stage2_experts`)*

#### B. 3rd-Place Model (Compact 96 MB Variant — Without `ConvNeXt-V2-Base`)

Public test set (`dataset/test.csv`):

```bash
CUDA_VISIBLE_DEVICES=0 python3 champion_v2.py predict \
  --preset 3rd-no-convnext \
  --data dataset \
  --output submissions/repro_3rd_place_no_convnext.csv
```

Flat TA hidden-test image folder:

```bash
CUDA_VISIBLE_DEVICES=0 python3 champion_v2.py predict \
  --preset 3rd-no-convnext \
  --images /path/to/TA_hidden_images \
  --output submissions/hidden_3rd_place_no_convnext.csv
```

*(Equivalent explicit `--stage1` flags:
`--stage1 runs/champ_v2_dinoL_s784_f0/best.pt:672,784:0.50 runs/champ_v2_dinoL_s784_f1/best.pt:672,784:0.50 --stage2-dir runs/champ_v2_stage2_experts`)*

---

# Legacy 32-pixel parent-conditioned native refinement

Selected model: encoder/decoder widths **48, 64, 96, 128**, correction head width
**48**, editable contour radius **32 native pixels**, two epoch-20 EMA experts.

This checkout keeps the selected model and its frozen parent dependencies.
Read [SETUP_COMPARISON.md](SETUP_COMPARISON.md) for architecture diagrams,
training details, measured results and differences from the original repository.

## Main files

- `wide_parent_residual_expert.py`: selected architecture, training, evaluation and prediction.
- `parent_cache.py`: frozen-parent cache preparation.
- `native_multiscale_expert.py`: shared native features, crops, losses and parent loading.
- Original supporting scripts, `localization/` and original `runs/` checkpoints:
  required parent pipeline, setup and reference verification.
- `runs/native_parent_residual_wide_r32_v4/`: selected weights and results.
- `submissions/native_parent_residual_wide_r32_v4_ep20_web.csv`: 500 test predictions.
- `CLEANUP_MANIFEST.json` and `CLEANUP_VERIFICATION.json`: removal and verification records.

The parent uses **DINOv2-S/14 and course-trained SAM2.1 Hiera Base+**.
The enclosing server folder named `dinov3` does not describe this selected model.

## Existing server environment

Work from `/home/mduong2/dinov3/CS4487-AI-Edit-Localization`.
The existing environment is `.venv`; data remains in `dataset`.
Training images and masks, 500 test images, generic SAM assets and cached
backbone files are preserved. Do not remove the frozen parent checkpoints.

Verify assets and run retained tests:

```bash
.venv/bin/python setup_detective_sam.py --verify-winner
.venv/bin/python -m unittest discover -s tests -p 'test_*.py'
```

The post-cleanup check passed 18 tests, verified the original parent asset hashes,
validated the unchanged training split, and reproduced two existing test
predictions exactly. The retained full CSV has 500 rows; its checksum is in
`CLEANUP_VERIFICATION.json`.

## Test prediction

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python wide_parent_residual_expert.py predict \
  --data dataset \
  --output submissions/my_32px_predictions.csv
```

Choose a new output filename: existing files are deliberately not overwritten.
For a particular image directory, add `--images /path/to/images`.
Prediction requires the trained parent assets and selected `experts.pt`;
training crop caches are not required.

Output columns are `ID,Predicted`. RLE is column-major with 1-based starts,
and masks retain each source image's dimensions. Scores are binarized at logit
zero (probability 0.5). The selected correction strength is 1.0.

## Training and evaluation

Existing server crop caches are complete. Legacy v2/v3 directory names refer
only to reused cache data, not additional selectable models.

```bash
.venv/bin/python wide_parent_residual_expert.py prepare
CUDA_VISIBLE_DEVICES=0 .venv/bin/python wide_parent_residual_expert.py fit --member 0
CUDA_VISIBLE_DEVICES=0 .venv/bin/python wide_parent_residual_expert.py fit --member 1
CUDA_VISIBLE_DEVICES=0 .venv/bin/python wide_parent_residual_expert.py evaluate
```

These commands target the existing selected run. Keep its artifacts unchanged
for reproducibility; to conduct a new experiment, supply
`--run-dir runs/my_new_32px_run` **before** the stage name on every command.
Fit uses the fixed 20-epoch recipe and existing last-state files for resumption.

For a fresh machine without parent training caches, first run:

```bash
.venv/bin/python parent_cache.py prepare
CUDA_VISIBLE_DEVICES=0 .venv/bin/python parent_cache.py cache --worker 0 --workers 4
CUDA_VISIBLE_DEVICES=0 .venv/bin/python parent_cache.py cache --worker 1 --workers 4
CUDA_VISIBLE_DEVICES=0 .venv/bin/python parent_cache.py cache --worker 2 --workers 4
CUDA_VISIBLE_DEVICES=0 .venv/bin/python parent_cache.py cache --worker 3 --workers 4
```

All four shards must finish before selected-model preparation. They may run
sequentially on one GPU. Then use the selected training commands above.
Source image data and mask layout follow the original repository's
`localization/data.py` and dataset configuration.

## Results and interpretation

The selected checkpoint's mean per-image validation IoU is **0.99211095**
and mean recall is **0.99566857**, across 500 images.
The original final experts reproduced on the same runtime score **0.98845030**
IoU. These are local validation results; no new Kaggle score is asserted here.

The retained model is the final epoch-20 EMA. Intermediate validation scores
were not recorded for this run, so it is not established as the best epoch.

## Local source-and-weights copy

The local `model_32px` copy includes the source, original trained parent
checkpoints, selected checkpoints, documentation, reports and final CSV.
It excludes the server's dataset, Python environment, generic upstream model
assets and large regenerable crop arrays. Those remain on the server.

On a fresh Linux/CUDA machine, install the dependencies using
`setup_detective_sam.py` (see `--help`) and use
`--prepare-winner` to fetch/verify the generic parent assets.
Provide the dataset before training or evaluation. Use a BF16-capable CUDA GPU.
Do not copy cache completion manifests without their corresponding arrays.
