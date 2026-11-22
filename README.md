# AI-edited image localization

## Winning public model: 0.97403

Group 29 reports **0.97403, first on the public leaderboard at the time of
submission**. This is not a hidden-test result. The submission was
`native_multiscale_expert_v1_web.csv` (SHA-256:
`379be828e7c54ba369d8e01a5ab5db4fd22f29b725904b4bc4c0c3aa1e29bfae`).
It improved on the team's previous public 0.96868 by 0.00535.

| Deployed module | Parameters | Role |
| --- | ---: | --- |
| DINOv2-S/14 ADN | 23,065,544 | Predict a coarse mask at 672 and 784 pixels with flip averaging; rank-8 LoRA on `qkv` and `proj`. |
| Native boundary MLP | 1,249 | Apply a learned correction to the DINO prior after EdgeSnap and hole closure. |
| Course-trained DetectiveSAM, SAM2.1 Hiera Base+ | 74,296,326 | Supply an automatic second mask probability from original, blur and noise streams; no clicks or SAM LoRA. |
| Three fusion MLPs | 48,675 | Combine the DINO prior, SAM probability and native colour evidence within a five-pixel contour band. |
| Native contour CNN | 25,225 | Use neighbouring pixels to refine scores within that same band. |
| Two native multiscale encoder-decoders | 356,484 | Independently learn fine boundaries from original RGB, gamut occupancy and local colour residuals. |
| **Total** | **97,793,503** | **6,623,635 parameters trained across the separate course fitting stages, not in one end-to-end run.** |

The last two experts read original pixels, not a resized copy: resampling can
erase the colour signatures that help distinguish an edit. Each expert is
evaluated normally and horizontally flipped. Their averaged logits are
combined with the frozen 0.96868 model at strength 1.25 within 16 native
pixels of its predicted contour. Outside this band, its mask is unchanged.
Multiple scales, image flips and EMA inference do not add model parameters.

Training used 4,096 unique images across both experts, 3,584 per expert,
at 12 native patches per image. Each ran 20 epochs and 33,600 EMA updates.
Small-area images were oversampled. Another 256 training images, disjoint
from both experts and all three earlier boundary-head fits, selected the
single fusion strength (1.25) before evaluation. No public or validation
image was used to fit the new experts or select their strength. The shared
500-image holdout has been reused across experiments and is not a blind test.

| Fixed 500-image comparison | 0.96868 model | With native experts |
| --- | ---: | ---: |
| Mean per-image IoU | 0.982166 | 0.988453 |
| Mean per-image recall | 0.989682 | 0.993436 |

Paired IoU gain: +0.006288 (bootstrap 95% interval [+0.005746, +0.006859]);
497 wins, 3 losses. The 125 smallest edited areas gained +0.011365 on average.
These are local results, not a predicted hidden score. In a clean copy of the
release with the network, original project and training reports blocked,
two renamed public images reproduced their submitted RLEs exactly. A fixed
sample of 24 held-out images (area-stratified, seed 97403) tested transport
separately: original mean IoU was 0.988816; lossless RGB PNG gave identical
masks on all 24. JPEG re-encoding at quality 90 with 4:2:0 chroma subsampling
gave mean IoU 0.000000 on the same 24. This is a stress test, not a score on
the TA's images. Preserve original decoded pixels; changing an already
recompressed JPEG to PNG will not restore lost evidence. The full 500-image
comparison is in `runs/native_multiscale_expert_v1/report.json`.

All six course-trained checkpoints are included in this repository as ordinary
Git files. No LFS, competition images or training cache are needed for
inference. The two generic base weights (DINOv2-S/14 and SAM2.1 Hiera Base+)
and upstream architecture code are obtained from their original publishers.
On a new machine with Python 3.11 and a BF16-capable NVIDIA GPU, run from
the cloned project root in PowerShell:

```powershell
py -3.11 .\setup_detective_sam.py --checkpoint base-only
$py = '.\.venv-detectivesam\Scripts\python.exe'
& $py .\setup_detective_sam.py --prepare-winner
& $py .\setup_detective_sam.py --verify-winner
& $py .\native_multiscale_expert.py predict --images 'D:\TA\images' --output .\submissions\expert_hidden.csv
```

Only setup needs internet. With an existing environment containing torch,
torchvision, SAM2, Hydra, OpenCV, SciPy and the image dependencies, start at
`--prepare-winner` with that interpreter. `--verify-winner` is strictly
offline, checks all six trained files, both base weights and the DINO source,
and fails on any mismatch. The public submission used torch 2.11.0+cu128
and torchvision 0.26.0+cu128; other GPU/software combinations need not give
bit-identical boundary decisions. Supply unmodified images with unique
filename stems; the exporter writes native-size 1-based column-major RLE and
refuses to overwrite an existing CSV.

For reproducing expert training, supply the original course training data
separately. The required split IDs and paired reference metrics are included,
not the images or masks. `fit --member 0` and `fit --member 1` resume at epoch
boundaries, `calibrate` locks the strength, and `trial` runs the comparison.
They use `runs/native_multiscale_expert_v1_retrain` (or `--run-dir <folder>`)
and cannot overwrite the published directory. The crop cache is about 3 GiB.

## Native contour model (public 0.96868)

The DINO/SAM2 submission `submissions/deadline_dino_sam2_native_f3_ema_web.csv`
scored **0.96737** on the public leaderboard. The team reports that its
successor `submissions/native_contour_context_v1_web.csv` scored **0.96868**.
That model is the frozen parent of the 0.97403 system above.

`native_contour_context.py` freezes that entire model. A 25,225-parameter
convolutional head reads its continuous scores and native image evidence and
can change pixels only within the original fusion band. It was fitted on 512
training images (no overlap with prior boundary-head fits or the 500-image
validation set). On the reused 500-image holdout, per-image mean IoU went from
0.981630 to 0.982166 (paired gain +0.000536, bootstrap 95% interval
[+0.000180, +0.001013]); recall rose from 0.989472 to 0.989682. Both validation
subsets had positive mean IoU gains, but the 251-image interval includes zero.
These results are not an estimate of a guaranteed public or hidden score.

For hidden images, keep all four parent checkpoints and backbone assets listed
below, plus `runs/native_contour_context_v1/context.pt`. From the project root:

```powershell
$py = 'C:\Users\m1522\AppData\Local\Programs\Python\Python311\python.exe'
& $py .\native_contour_context.py predict --images 'D:\TA\images' --output .\submissions\contour_hidden.csv
```

No retraining, labels, reference images, or manual prompts are needed. Two
renamed public images reproduced their exported RLEs with the competition
dataset directory inaccessible during prediction. The full paired results
are in `runs/native_contour_context_v1/report.json`.

## Deadline submission: native DINO/SAM2 fusion

`deadline_sam_hybrid.py` keeps the validated DINOv2-S/14 rank-8 LoRA EMA
model (672/784, flip, native EdgeSnap and hole closure) and its 320-image
boundary head. Inside a five-native-pixel band on either side of its predicted
contour, three residual heads combine native colour and forensic evidence, the
incumbent probability, and the separately course-trained DetectiveSAM Hiera
Base+ probability. Outside the band the incumbent mask is unchanged.

The heads (not the backbones) use three image-level area-stratified folds of
480 training IDs and EMA. Neither backbone saw the 500 validation IDs in
training. Those IDs have been used for earlier model selection, not a fresh
blind test. One frozen pass supplies features to all three heads. The report
compares against the actual incumbent, and against neutralizing the SAM feature
at inference (a sensitivity check, not a retrained no-SAM model). The fixed
release gate requires mean paired IoU gain >= 0.0005, positive lower paired
bootstrap bound, positive gain in both validation subsets and after dropping
the five biggest gains, and mean recall loss no worse than 0.0003.

Use the same system Python + BF16 CUDA environment as the DINO and course SAM
runs. From the competition project root, **with the existing completed trial**:

```powershell
$py = 'C:\Users\m1522\AppData\Local\Programs\Python\Python311\python.exe'
& $py .\deadline_sam_hybrid.py predict --images 'D:\TA\images' --output .\submissions\deadline_hidden.csv
```

For a manifest-based set use `--data <root>` instead. Preserve the locally
cached DINOv2 source and ViT-S backbone, SAM2 package and official architecture
plus generic weights in `checkpoints/DetectiveSAM`, and these trained files:

```text
runs/adn_dinov2_s_s784_aug-light_r8_ema/best.pt
runs/small_boundary_trial_v1/head.pt
runs/detective_sam_cityu_decoder/best.pt
runs/deadline_sam_native_v1/fusion.pt
```

The first three files are hash-checked on export. No DINO or SAM training,
validation JSON, train masks, hand prompts or per-ID configuration are needed
for prediction. It writes a new `ID,Predicted` CSV in column-major order and
refuses to overwrite. For a clean rerun with the source training data and prior
validation artifacts present, `trial --smoke` exercises each branch without
saving; `trial --export-if-better` fits once and exports only if the gate passes.
An existing completed trial is not overwritten. Keep the official public SAM
checkpoint setup and these course-trained SAM weights separate.

## Train our own DetectiveSAM on the course masks

`train_detective_sam.py` builds the published architecture with the generic
SAM2.1 Hiera Base+ checkpoint. Both task adapters start randomly initialized;
no official forgery detector, DINO predictions, original unedited image, or
ground-truth prompts are used. The image encoder and SAM prompt encoder are
frozen. The adapter-only recipe trains 967,925 parameters. `--tune-decoder`
also tunes the pretrained SAM mask decoder at a lower LR (5,183,034 trainable
parameters in total). The upstream positional encoding is computed live so its
projection can learn; we do not use the inference-only detached cache.

From the project directory, the following PowerShell commands train the decoder
variant. The setup command is for a new machine (Python 3.11 and compatible
CUDA GPU); `base-only` downloads no task-specific detector. An environment with
working torch, torchvision, SAM2, Hydra, OpenCV and the downloaded base can
also run the training script directly.

```powershell
py -3.11 .\setup_detective_sam.py --checkpoint base-only
$py = '.\.venv-detectivesam\Scripts\python.exe'
& $py .\train_detective_sam.py train --tune-decoder --epochs 12
```

Use `--smoke` without `--epochs` for a separate 4-train/2-val, one-epoch check.
To resume after interruption, repeat the original train command with `--resume`;
the latest completed epoch is restored, including AdamW. Even an interruption
during the first epoch can restart from its initial state. Use a fresh run
directory for changed options. `--tune-decoder` and the adapter-only default
have separate output directories. Neither replaces an existing best submission.

The production-sized run uses the existing disjoint 4,500/500 course split.
Each input is a 512-square RGB image with blur and Gaussian noise streams. BCE
and soft Dice use BOX-resized coverage targets and matched horizontal flips.
One image per forward, four per optimizer update; BF16 on CUDA, AdamW,
cosine LR (adapters `3e-4`, optional decoder `2e-5`). We select the best
epoch by **mean per-image IoU at native resolution**, not training loss. These
are our course-specific training choices, not the authors' unpublished recipe.

```powershell
$best = '.\runs\detective_sam_cityu_decoder\best.pt'
& $py .\train_detective_sam.py validate --weights $best
& $py .\train_detective_sam.py predict --weights $best --output .\submissions\detective_cityu_web.csv
& $py .\train_detective_sam.py predict --weights $best --images 'D:\TA\images' --output .\submissions\detective_cityu_hidden.csv
```

`validate` pairs the best checkpoint with the archived v1 incumbent on the
same 500 IDs. `predict` requires only our trained weights, the fixed generic
SAM2 base, architecture code and test images. No validation files, labels,
per-image overrides or network access are needed. Verify the course policy on
generic pretrained backbones before submission.

## Official DetectiveSAM inference

This is an independent, pretrained alternative to the DINO pipeline. The
[author release](https://github.com/Gertlek/DetectiveSAM/tree/2ca86f12f6bab76ed693ddf105f7baa23f10b991)
is inference-only. Setup downloads matching inference source, configs, one demo,
the chosen detector and SAM2.1 Hiera Base+ from an [immutable snapshot](https://huggingface.co/Gertlek/DetectiveSAM/tree/a90e147e985ef8f532d3b38d9319e494275201a9).
It verifies SHA-256 on both weight files (621 MB total), installs CUDA 12.4
PyTorch wheels and pinned Meta SAM2 into `.venv-detectivesam`, and leaves the
existing environment alone. Setup needs internet, Python 3.11 and several GB
of free disk space; the commands after setup work offline. Use a compatible
NVIDIA driver for GPU inference, or pass `--device cpu` to validate/predict.

PowerShell, from the competition project root:

```powershell
py -3.11 .\setup_detective_sam.py
$py = '.\.venv-detectivesam\Scripts\python.exe'
& $py .\detective_sam.py verify
& $py .\detective_sam.py validate --limit 2
& $py .\detective_sam.py validate
& $py .\detective_sam.py predict --output .\submissions\detective_sam_sota_web.csv
```

`verify` runs the author's CPU demo test with its original paired demo inputs
(SOTA Flux reference IoU 0.8703024869, F1 0.9306542583). It is distinct from
the competition path. For both validation and competition prediction the same
competition image is supplied as source and target, with no mask, point, box,
TTA or DINO postprocessing. The official checkpoint sets the 512-square image
transform and perturbations. To meet the competition output contract, we resize
its floating probability map bilinearly to the native dimensions, then apply
the official strict `> 0.5` threshold and encode 1-based, column-major RLE.

Full validation writes `runs/detective_sam_sota/holdout500.json`: native
per-image IoU/recall and paired differences against the archived 320-image v1
head on the same 500 development IDs (reference mIoU 0.9807769663). Limited
validation only prints unless `--output` is supplied. Prediction does not
read the archive or the training data. By default, it follows `test.csv` order.
For the TA's flat directory of new images (filename stems are IDs):

```powershell
& $py .\detective_sam.py predict --images 'D:\TA\images' --output .\submissions\detective_sam_hidden.csv
```

Alternatively pass `--data 'D:\TA\dataset'` for the same manifest layout as
the public set. Export writes a new `ID,Predicted` CSV and refuses to overwrite.
To use the author's original baseline instead of the SOTA variant, pass
`--checkpoint detective_sam` to setup and to each command. Confirm that external
task-specific weights are permitted before using either variant for grading.

## Workspace layout

```text
dataset/                      Original competition package; do not modify
checkpoints/
  sam_vit_h_4b8939.pth         Downloaded original SAM-H weights
  backbones/                  Official torchvision encoder weights
localization/
  data.py                     RLE, stratified splits, geometry and augmentation
  ema.py                      Trainable-parameter EMA and buffer handling
  training.py                 Shared training, evaluation, resume and prediction
  models/
    base.py                   Checkpoint-state interface
    unet.py                   ResNet18/34 U-Net
    sam.py                    Promptless SAM + encoder Q/V LoRA
    adn.py                    ADN-DINOv2 (Base & Small) + LoRA + native forensic fusion
runs/
  benchmarks/                 Short timing measurements
  <model-specific-run>/       config, split, metrics, best.pt and last.pt
submissions/                  Explicitly generated submission CSVs
tests/                        Data, models, EMA and end-to-end tests
run.py                        Single command-line entry point
```

The former root-level baseline modules have moved into `localization`.
Different model/augmentation/EMA configurations get distinct default run names.
The trainer refuses to overwrite an existing nonempty run without `--resume`.

## Baseline settings

- Default model: U-Net + ImageNet-pretrained ResNet18; ResNet34 is selectable.
- 512 input, BF16, U-Net batch 8, AdamW learning rate 3e-4.
- Approximately 4,500 training / 500 validation images, stratified by edited area.
- Aspect-ratio-preserving resize and mean-color padding; exclude padding from
  BCE + Dice loss.
- Light augmentation: paired horizontal/occasional vertical flips, plus mild
  brightness, contrast and saturation changes on RGB only. No strong blur,
  compression or random crops in the initial baseline.
- EMA is enabled with warmup and maximum decay 0.999. Track trainable parameters
  only, copy current buffers (including BatchNorm statistics), and use EMA for
  validation and prediction. Save raw weights/optimizer and EMA separately so
  resume continues the actual training state.
- Gradient clipping and finite-loss/prediction checks.
- No encoder feature caching in any model or experiment in this project.

SAM uses actual 512 encoder input, rank 8 and eight learned sparse prompt tokens
by default. Freeze the original encoder/prompt encoder; train encoder Q/V LoRA,
learned prompts and the single-mask decoder, with block-level checkpointing.
Input size and rank are independent: `--image-size 512 --rank 512` is supported.
Use `--batch-size 1` for the initial SAM configuration.

Augmentation and EMA are hypotheses, not guaranteed improvements. Use the same
split with `--augmentation none --no-ema` for a plain comparison.

## Dataset caveats

Local `dataset/README.txt` and `dataset/manifest.json` specify **column-major,
1-based RLE**; image overlays support that convention. The competition web page
instead says row-major. Training uses the local column-major labels.

The local submission template has `ID,annotation,height,width,Usage`, whereas
the web page specifies `ID,Predicted`. Confirm both submission conventions with
the organizer. Prediction requires explicit format and RLE-order flags.

No original-image grouping or edit-model metadata is available in the training
CSV, so this does not guarantee absence of same-source leakage.

Validation computes per-image IoU and Recall at **original image resolution**,
then averages across images. Empty-mask rules follow the competition page.
Sweep thresholds 0.1 through 0.9. Until the metric weights are confirmed, select
checkpoints/thresholds by mIoU, not an assumed competition score.
If the confirmed score is `(1-w) * mIoU + w * mRecall`, pass `--recall-weight w`.

## Windows PowerShell commands

Run from the workspace. These commands use the already-installed system Python,
not the workspace's empty `.venv`.
If VS Code/Pylance reports missing `torch` or `numpy`, select this existing
system interpreter using **Python: Select Interpreter**; do not install another
copy of the packages into the empty workspace environment.

```powershell
$py = 'C:\Users\m1522\AppData\Local\Programs\Python\Python311\python.exe'

# The small official encoder weight is downloaded once if missing.
& $py .\run.py benchmark --model unet_resnet18 --workers 2 --steps 20 --val-steps 30 --report .\runs\benchmarks\unet_resnet18.json

# First baseline: 3 epochs, not a convergence claim.
& $py .\run.py train --model unet_resnet18 --workers 2 --epochs 3

# Extend to 10 total epochs, preserving raw weights, optimizer, EMA and split.
& $py .\run.py train --model unet_resnet18 --workers 2 --epochs 10 --resume .\runs\unet_resnet18_s512_aug-light_ema\last.pt

# Select the larger U-Net encoder, with a separate automatic output directory.
& $py .\run.py train --model unet_resnet34 --workers 2 --epochs 3

# SAM is still available; it does not cache encoder features.
& $py .\run.py train --model vit_h --checkpoint .\checkpoints\sam_vit_h_4b8939.pth --workers 2 --epochs 3

# Lightweight ADN-DINOv2-Small (23.07M total, 1.01M trainable) with native forensic fusion:
& $py .\run.py train --model adn_dinov2_s --workers 2 --epochs 12
& $py .\run.py predict --weights .\runs\adn_dinov2_s_s448_aug-light_r8_ema\best.pt --threshold 0.35 --output-csv .\submissions\adn_dinov2_s_ep12_thr035_web.csv --rle-order column --submission-format web

# EXAMPLE ONLY: confirm the conventions with the organizer before uploading.
& $py .\run.py predict --weights .\runs\unet_resnet18_s512_aug-light_ema\best.pt --output-csv .\submissions\unet_resnet18.csv --rle-order column --submission-format web

& $py -m unittest discover -s .\tests -v
```

Pass `--val-fraction 0.05` for approximately 4,750/250 if desired. Keep the split
fixed for fair model comparisons. Use `--output` for distinct repeated trials.
The default seed is 4487.

The benchmark includes real image loading, mask decoding, backward propagation,
optimizer/EMA updates and original-resolution validation. It estimates epoch
time; short validation samples include worker startup and may overestimate
steady-state validation cost. Longer runs are needed for thermal behavior.
`benchmark --random-init` is available to test compute before downloading
weights, but **does not measure pretrained model quality**.

Measured pretrained U-Net/ResNet18 on the RTX 4060 Laptop 8GB: 14.33M parameters,
512 input, BF16, batch 8, two workers, augmentation and EMA. Twelve batches
averaged 0.403 seconds after warmup; peak allocated CUDA memory was 1.80 GiB.
Use the completed epoch times in `metrics.jsonl` rather than extrapolating
validation time from only five images.

Completed first run: `runs/unet_resnet18_s512_aug-light_ema`, seed 4487,
4,500/500 split. Per-image metrics are averaged at original resolution; thresholds
and the best checkpoint were selected by mIoU, not an assumed competition score.

| Epoch | mIoU | mRecall | Threshold | Train + validation |
| --- | --- | --- | --- | --- |
| 1 | 0.2215 | 0.5118 | 0.2 | 5.82 min |
| 2 | 0.2618 | 0.4489 | 0.3 | 5.79 min |
| 3 | 0.2900 | 0.5187 | 0.2 | 5.78 min |

Total training/validation time was 17.39 minutes, excluding checkpoint writes
and initial setup. The best EMA checkpoint was reloaded and predictions checked.
Three epochs establish an executable baseline, not convergence or an EMA/
augmentation improvement claim.

Training saves `config.json`, `split.json`, `metrics.jsonl`, `best.pt` and
`last.pt`. U-Net checkpoints include all learned weights and BatchNorm buffers,
so inference does not need to download its original pretrained encoder again.
SAM checkpoints omit frozen parameters; keep the original SAM checkpoint.

## Relevant research

- [ForensicsSAM (2025 preprint)](https://github.com/siriusPRX/ForensicsSAM):
  directly adapts SAM for forgery localization using encoder LoRA (rank 8 in
  qkv and MLP projections) and a fine-tuned mask decoder, without user prompts.
  Its additional adversarial-robustness modules are not part of our baseline.
- [Detective SAM (ICLR 2026)](https://proceedings.iclr.cc/paper_files/paper/2026/hash/262dd62fd1bbb30d6a6b4d578f5e65ff-Abstract-Conference.html):
  SAM2 with forensic feature/mask adapters and automatic prompting for AI-edit
  localization. Its public repository is inference-only, not a drop-in training
  implementation of our SAM-H/LoRA/learned-token baseline.
- [TruFor (CVPR 2023)](https://github.com/grip-unina/TruFor): RGB plus learned
  noise-sensitive fingerprints for forgery localization.
- [MVSS-Net (ICCV 2021)](https://github.com/dong03/MVSS-Net): noise/boundary clues
  and multi-scale supervision.
- [IML-ViT](https://github.com/SunnyHaze/IML-ViT): high-resolution windowed ViT,
  feature pyramid and edge supervision.
- [FakeShield (ICLR 2025)](https://github.com/zhipeixu/FakeShield): multimodal
  explainable forgery detection plus SAM-based localization, including AI edits.

FakeShield's official [checkpoint](https://huggingface.co/zhipeixu/fakeshield-v1-22b)
contains DTE-FDM (13B-class LLaVA), MFLM (7B-class GLaMM plus vision modules) and
DTG, totaling about 44.16GB of repository files (41.12GiB), before separately
requested assets. It is not just a small SAM adapter. The original demo switches
between Transformers 4.37.2 and 4.28.0 and requires additional dependencies.
Do not run its installation/demo scripts in this existing shared environment.
The released models support direct research inference, but their SD-inpainting
training does not establish performance on this competition's editors.
