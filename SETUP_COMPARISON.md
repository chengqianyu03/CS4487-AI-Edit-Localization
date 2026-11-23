# Selected 32-pixel setup versus the original repository

## Scope and reference

The retained setup uses `wide_parent_residual_expert.py`, widths
**48, 64, 96, 128**, a **48-channel correction head**, and a **32-pixel editable
radius**. Its checkpoint is `runs/native_parent_residual_wide_r32_v4/experts.pt`.

The original reference is the winning public model described in your friend's
repository at commit `4518ce6553a365b9283ece077d79d0e1af657e05`. That README reports a historical public
Kaggle score of **0.97403**. The comparison below concerns the original final
native experts and your replacement experts. The earlier DINO/SAM pipeline
remains the same.

## What stayed the same

- DINOv2-S/14 ADN supplies coarse predictions at 672 and 784 pixels with
  horizontal-flip averaging. Its existing rank-8 LoRA on `qkv` and `proj`
  is unchanged and frozen during native-expert training.
- The native boundary MLP, EdgeSnap/hole closure, course-trained DetectiveSAM
  (SAM2.1 Hiera Base+), three fusion MLPs and native contour CNN remain frozen.
- Those components produce the parent logit map, denoted `z_parent`.
  This parent is the earlier public 0.96868 pipeline.
- Each setup uses two independently trained EMA experts, with normal and
  horizontally flipped expert predictions averaged at inference.
- Native expert inputs use original pixels. The coarse backbones still perform
  their own resizing; the native experts do not globally stretch images.
- The training split, sampling seed, optimizer, epochs and auxiliary boundary
  supervision follow the same recipe.

The selected setup uses **DINOv2**, despite the server's enclosing folder
being named `dinov3`. The deleted DINOv3 experiments are separate work.

## Architecture changes

| Component | Friend's original native experts | Selected 32-pixel experts |
| --- | --- | --- |
| Encoder/decoder channels | 24 / 32 / 48 / 64 | **48 / 64 / 96 / 128** |
| Input channels | 12 native image features | **13**, adding parent probability |
| Decoder output width | 24 | **48** |
| Outputs | Standalone mask logit and boundary logit | Boundary logit and residual mask correction |
| Boundary-to-mask connection | Shared decoder, separate output channels | Boundary probability explicitly enters correction head |
| Correction head | No parent-conditioned correction head | **49 → 48 → 1**, using 3×3 then 1×1 convolutions with SiLU |
| Final correction initialization | Standalone mask prediction starts from learned random initialization | Final correction convolution starts at zero |
| Parameters per expert | **178,242** | **727,442** |
| Parameters across two experts | 356,484 | **1,454,884** |
| Final editable radius | 16 native pixels | **32 native pixels** |
| Selected fusion/correction strength | 1.25 | **1.0** |

The original model already had a boundary prediction and boundary loss.
Your change explicitly connects the boundary prediction to the mask correction;
it does not introduce boundary supervision for the first time.

### Original final expert

```mermaid
flowchart TD
    X["12 native image features"] --> E["Encoder-decoder: 24/32/48/64"]
    E --> M["Independent mask logit"]
    E --> B["Boundary logit: auxiliary loss"]
    M --> F["Fuse with frozen parent scores"]
    P["Frozen parent logits"] --> F
    F --> O["Update only within radius 16"]
```

The expert learns a standalone mask. The parent prediction is combined with
its output after expert inference. The deployed score within the band is:

```text
clip(z_parent, -6, 6) + 1.25 * clip(mean_expert_mask_logit, -10, 10)
```

### Your selected final expert

```mermaid
flowchart TD
    P["Frozen parent logits"] --> Q["Sigmoid: parent probability"]
    X["12 native image features"] --> C["Concatenate: 13 channels"]
    Q --> C
    C --> E["Encoder-decoder: 48/64/96/128"]
    E --> F["48 decoder feature channels"]
    F --> B["Boundary logit"]
    B --> S["Sigmoid: boundary probability"]
    F --> D["49-channel concatenation"]
    S --> D
    D --> H["Correction head: 49 to 48 to 1"]
    H --> A["Add correction to parent logits"]
    P --> A
    A --> O["Update only within radius 32"]
```

Each expert learns a correction `delta`. With the selected strength of 1.0:

```text
z_final = z_parent + mean_expert_delta
mask = z_final >= 0
```

Only pixels in the editable band are updated. Outside it, the parent mask
is preserved. The band is selected from the **predicted parent contour**,
not from ground truth. The implementation uses a square max/min-filter
neighbourhood of size `2 * radius + 1`; radius 32 therefore uses a 65×65
neighbourhood.

Zero initialization of the last correction convolution makes the initial
final prediction reproduce the parent mask. The encoder-decoder still has
additive residual blocks and concatenated encoder-to-decoder skip connections.

## Training changes

The essential objective change is **where mask supervision is applied**.

- Original: mask BCE/Dice supervise the expert's standalone mask logits.
- Selected setup: mask BCE/Dice supervise
  `z_parent + editable_band * predicted_delta`.

The parent logits are cached predictions from the frozen pipeline. Ground
truth is used for crop sampling and loss targets. It is not a parent-input
channel. Parent logits, RGB, editable-band masks and targets undergo the same
rotations and flips.

The underlying loss retains the original weighted BCE, 0.25 Dice for crops
containing foreground, and 0.15 weighted boundary BCE. The valid supervised
core excludes the crop margin and ignores padding targets marked 255.

| Training setting | Retained value |
| --- | --- |
| Unique native-expert training images across both members | 4,096 |
| Unique training images per member | 3,584 |
| Calibration images | 256, disjoint from native-expert fitting |
| Shared validation images | 500, disjoint from fitting |
| Native crops per image | 12 |
| Crop size / loss margin | 128×128 / 24 pixels |
| Supervised core | 80×80 valid pixels |
| Batch size | 32 |
| Epochs | 20 |
| EMA updates per member | 33,600 |
| Optimizer | AdamW, LR 0.0009, weight decay 0.003 |
| Schedule | Cosine decay to LR 0.00004 |
| EMA decay / gradient clipping | 0.995 / 2.0 |
| Augmentation | Joint right-angle rotation and horizontal flip |
| Oversampling | Small edited-area images |

The 32-pixel training band is constructed from the cached full-image
16-pixel band by a further 16-pixel dilation. The 24-pixel crop margin provides
enough context for this to be exact at valid supervised pixels. Tests include
image edges and small images. Inference constructs the band on the full
parent mask directly.

The exported checkpoint uses the **final epoch-20 EMA weights**. Intermediate
validation scores were not recorded for this 32-pixel run, so epoch 20 has
not been established as the best epoch.

## Measured results

The following comparison uses the same 500 images and the original model's
independently reproduced report on the current runtime.

| Setup | Mean per-image IoU | Mean recall |
| --- | ---: | ---: |
| Original winning native experts | 98.8450% | 99.3432% |
| Selected wide parent-conditioned experts, radius 32 | 99.2111% | 99.5669% |

The observed mean IoU gain is **0.3661 percentage points**.
The paired bootstrap 95% interval for the gain is
[0.3160, 0.4226] percentage points.

Your friend's original README reports mean IoU 0.988453; the same-runtime
reproduction is slightly different because the published run used another
GPU/software runtime. This cleanup does not change the selected weights.

These figures are local validation results. The holdout has been reused across
experiments. A numerical Kaggle score for this specific selected checkpoint
has not been supplied here, so no new public or hidden-test score is claimed.

This comparison measures the combined changes in conditioning, objective,
capacity and band radius. It does not isolate which change caused each gain.

## Files retained and why

| File or folder | Purpose |
| --- | --- |
| `wide_parent_residual_expert.py` | Selected model, training, calibration/evaluation and export |
| `parent_cache.py` | Frozen-parent cache preparation; extracted from the earlier experiment |
| `native_multiscale_expert.py` | Original expert/reference implementation and shared native-data utilities |
| Other original root scripts and `localization/` | Frozen parent, model loading, data, loss, EMA and original CLI support |
| `setup_detective_sam.py`, original tracked `runs/` assets | Setup/checksum verification and parent checkpoints/reference splits |
| `runs/native_parent_residual_wide_r32_v4/` | Selected trained weights, resume state, calibration, results and band cache |
| `runs/native_parent_residual_v3/` | Only reused parent-logit/band caches, RGB link and cache manifests |
| `runs/native_multiscale_expert_boundary_v2/` | Only reused RGB/target cache and its split/completion manifests |
| `dataset/`, `.venv/`, `checkpoints/DetectiveSAM/` | Existing server data, environment and required SAM assets |
| `submissions/native_parent_residual_wide_r32_v4_ep20_web.csv` | Retained 500-image test submission |
| `CLEANUP_MANIFEST.json` | Auditable list of removed paths and preserved model checksum |

The legacy cache format identifier and directory names are retained to preserve
existing split/checkpoint identities. Their previous expert weights, predictions
and diagnostic files have been removed. The 64-pixel model, unused DINOv3 assets,
old experiment runs, old CSVs and the redundant extracted-data ZIP were removed.

See [README.md](README.md) for the selected inference and training commands.

