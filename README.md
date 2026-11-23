# AI-edited image localization

Two baselines share the same data loading, validation and checkpoint pipeline:
U-Net with a pretrained ResNet18/34 encoder, and promptless SAM with Q/V LoRA.
Use the existing Python 3.11 installation with PyTorch, torchvision,
`segment_anything`, NumPy and Pillow. No new environment or packages are needed.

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

## ADN with DINOv3 Small

Select `--model adn_dinov3_s` to train the ADN decoder and forensic fusion with
DINOv3 ViT-S/16 and attention LoRA. The default input is 448×448 and any
custom size must be a multiple of 16. Install `timm==1.0.26` alongside the
project's PyTorch dependencies. The model loads the
[timm LVD-1689M weights](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m).
For offline use, save the model's `model.safetensors` as
`checkpoints/backbones/dinov3_vits16_lvd1689m.safetensors`. Use the same pretrained
backbone weights for training, resume, and prediction.

```bash
python run.py train --model adn_dinov3_s --val-fraction 0 --epochs 3
```

`--val-fraction 0` trains on every labeled image. These runs save `last.pt`
after each epoch. Prediction uses a fixed threshold of 0.5 unless you pass
`--threshold`. With a positive validation fraction, the trainer also saves
`best.pt` and selects a threshold on validation data.

Select `--model adn_dinov3_splus` to use DINOv3 ViT-S+/16 with the same ADN
decoder. The S+ model uses the
[timm S+ LVD-1689M weights](https://huggingface.co/timm/vit_small_plus_patch16_dinov3.lvd1689m).
For offline use, save its `model.safetensors` as
`checkpoints/backbones/dinov3_vits16plus_lvd1689m.safetensors`.

For rank-16 attention and SwiGLU LoRA with a 10% validation split:

```bash
python run.py train --model adn_dinov3_splus --image-size 784 --rank 16 --lora-alpha 32 --lora-ffn --val-fraction 0.1 --epochs 20
```

The LoRA rank and alpha apply to both sets of projections. The trainer saves
the epoch with the highest validation mIoU to `best.pt`.

Select `--model adn_dinov3_b` for DINOv3 ViT-B/16 with attention LoRA.
For offline use, save the
[timm Base LVD-1689M weights](https://huggingface.co/timm/vit_base_patch16_dinov3.lvd1689m)
as `checkpoints/backbones/dinov3_vitb16_lvd1689m.safetensors`.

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
