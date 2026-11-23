# 32-pixel parent-conditioned native refinement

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
