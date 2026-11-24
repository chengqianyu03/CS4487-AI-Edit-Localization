# DINOv2-S/14 single-model baseline

**Historical public score: 0.96245.** This is the single-scale recipe used for
the archived submission `adn_dinov2_s_ep12_zero672_web.csv`, not a new leaderboard
evaluation or a hidden-set result. The branch does not contain the winning
ensemble, course images or masks, or submission files.

## Configuration

| Setting | Value |
| --- | --- |
| Backbone | DINOv2 ViT-S/14, 12 blocks, embedding width 384 |
| Fine-tuning | Rank-8 LoRA (alpha 16) on `qkv` and `proj` in every block; original ViT weights frozen |
| Trained weights | Epoch 12 EMA (decay 0.999); 23,065,544 total parameters, 1,008,968 trainable |
| Training | 448 square canvas, 4,500 fit / 500 validation images, batch 8, LR 0.0003, light augmentation, seed 4487 |
| Inference | One 672 square canvas, aspect ratio preserved with padding, BF16 on CUDA, threshold 0.35 |
| Postprocessing | Crop padding, bilinear resize logits to native size, sigmoid, native forensic hole fill, threshold |
| Excluded | SAM2, learned boundary refiners, native CNN experts, ensembling, flip TTA, EdgeSnap |

The RGB path takes four normalized DINO feature taps (blocks 2, 5, 8, 11,
zero-indexed), concatenates them and projects 1,536 channels to 256 on a
48-by-48 grid. A second path computes three YCbCr lookup features before
resizing, and fixed SRM filters on resized RGB. Six pooled cues (prototype
entropy, neighbor inconsistency, two SRM statistics and two YCbCr statistics)
modulate the CNN decoder at two resolutions via FiLM. The final feature map
is fused with resized RGB, three SRM channels and six learned forensic
channels, then projected to a single edit logit per pixel.

Open [architecture.drawio](architecture.drawio) in diagrams.net or draw.io
Desktop. All nodes, labels and connections are editable.

## Run

In Windows PowerShell, from the extracted source tree or cloned branch:

```powershell
py -3.11 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install torch==2.11.0+cu128 torchvision==0.26.0+cu128 --index-url https://download.pytorch.org/whl/cu128
& $py -m pip install -r requirements.txt
& $py .\baseline_096.py prepare
& $py .\baseline_096.py verify
& $py .\baseline_096.py predict --images 'D:\images' --output .\predictions.csv
```

`prepare` obtains the pinned official DINOv2 source and generic ViT-S/14 weights.
`verify` and `predict` can then run offline. `--data <competition-directory>`
uses `test.csv` and its original image order instead of filename stems.
`--device cpu` uses FP32 and may not reproduce CUDA BF16 decisions exactly.
Outputs are `ID,Predicted`, with 1-based column-major RLE at native size.
The script refuses to overwrite an existing output. Use original image files;
resizing or lossy re-encoding can destroy the forensic signal.

## Checkpoint

[dino_small_096_inference.pt](dino_small_096_inference.pt) contains 4,072,166
bytes of inference state. The original training checkpoint was stripped of
optimizer state, RNG state and split IDs; all 111 EMA tensors were verified
equal before and after repackaging. It is not a training-resume checkpoint.

SHA-256: `c1b76a7f79da2d5ca7bad7248aefeaab1daab11b3c4325a0b84b0e94735b997f`.
The generic pretrained DINOv2 backbone is downloaded separately.