# Clean Coarse-to-Fine Training

## Workflow

The default training workflow is now:

1. **Coarse Stage A:** frozen geometry-retargeted aggregator LoRA, new Coarse
   decoder/heads, 50,000 steps at downstream LR `5e-5`, DexYCB + HO3D.
2. **Coarse Stage B:** full Stage A model warm-start, joint LoRA + decoder
   finetuning, 30,000 new steps, add OakInk.
3. **Ordered-Vertex Refiner:** full Stage B model warm-start, freeze all Coarse
   modules, train a new Refiner for 12,000 steps.

The former Tiny-MANO Coarse warm-start training commands/configs are removed.
Stage A settings follow the completed Clean-v3 `5e-5/50k` experiment; Stage B
follows the matching fixed-camera-weight `30k` config. Refiner architecture
and optimization settings follow the final confidence-only Ordered-Vertex
experiment, but its base is now the new clean Stage B model.

**This clean pipeline is not the historical warm-start chain of the published
checkpoint.** Both archived Stage A LR experiments completed 50k, but this
release does not claim a completed/evaluated clean A+B+Refiner reproduction.
The README score table still belongs to the separately published historical
checkpoint. Geometry-retargeting code remains included as the initializer
preparation component; this guide starts after that preparation.

## Prepare Initializers and Data

All commands run from the repository root. Install dependencies and follow
[data preparation](data.md). Prepare:

```text
checkpoints/vggt.pt                         # matching VGGT base weights
checkpoints/geometry_retargeting/lora_only.pt # geometry-only retargeted LoRA
assets/mano_v1_2/                           # separately licensed MANO
data/POEM-v2/dataset_tars/DexYCB_mv/
data/POEM-v2/dataset_tars/HO3D_mv/
data/POEM-v2/dataset_tars/HO3D_mv_test/
data/POEM-v2/dataset_tars/Oakink_mv/
```

`model.lora_checkpoint` accepts a LoRA-only file or a trusted retargeting
checkpoint containing a `lora` mapping. It loads only aggregator LoRA A/B
tensors, not a previous Coarse decoder. The archived Stage A initializer was a
LoRA-only extraction from a checkpoint whose VGGT branch had remained frozen;
all 192 LoRA tensors were unchanged at Stage A step 50,000.

Use a **geometry-only retargeting initializer** paired with its matching VGGT
base. Do not substitute the final jointly finetuned LoRA in the downloadable
Coarse-to-Fine model. The geometry-only initializer is not distributed inside
that final inference file. Preserve the initializer's provenance when creating
your own release.

## Stage A: Frozen-LoRA Coarse Bootstrap

Config: `configs/coarse_stage_a.yaml`.

Freeze VGGT base and aggregator LoRA. Initialize GGC, camera head, and hand
head anew; DPT-balanced memory uses compatible partial initialization from the
official VGGT point head. There is no old Coarse model warm-start.

```bash
CONFIG=configs/coarse_stage_a.yaml GPUS=0,1,2,3 \
  bash scripts/train_reconstruction.sh
```

A Coarse `WARM_START` is rejected for Stage A. `RESUME` remains available to
continue the same Stage A run.

## Stage B: Joint LoRA and Decoder Finetuning

Config: `configs/coarse_stage_b.yaml`.

Load Stage A **model weights only**. Reset optimizer, scheduler, scaler, and
step; train 30,000 additional optimizer steps. Train aggregator attention LoRA,
DPT memory, GGC, camera head, and hand head. Official non-LoRA VGGT weights
remain frozen. The full Stage A checkpoint supplies VGGT as well, so no
separate base or LoRA initializer is reloaded in this stage.

```bash
CONFIG=configs/coarse_stage_b.yaml GPUS=0,1 \
WARM_START=outputs/coarse_stage_a/checkpoints/checkpoint.pt \
  bash scripts/train_reconstruction.sh
```

The entry point rejects a missing warm-start/resume, and checkpoint loading
checks for the full frozen VGGT state as well as learned Coarse tensors.

## Refiner: Confidence-Only Ordered Vertices

Config: `configs/refiner.yaml`.

Freeze the complete Stage B Coarse model, including LoRA, DPT memory, GGC,
camera head, and hand head. Train only the new Refiner:

- Layers `[2,4,8,9]`, three scales `[37,74,148]`.
- Dense sampling at 778 projected MANO vertices.
- Per-vertex layer-scale sigmoid gates, confidence-only view aggregation.
- `OrderedVertexResidualHead`: `[B,778,128]` vertex features, per-vertex
  bottleneck 16, preserved vertex ordering instead of global mean/max pooling.
- Additive 6D pose, betas, and root-UV/log-depth residuals; one step, no camera
  residual.

```bash
CONFIG=configs/refiner.yaml GPUS=0 \
WARM_START=outputs/coarse_stage_b/checkpoints/checkpoint.pt \
  bash scripts/train_reconstruction.sh
```

Existing `refiner.*` tensors are excluded from warm-start, so the Refiner is
new even if the supplied checkpoint accidentally includes an older Refiner.
Optimizer/scheduler/scaler and step start afresh.

## Optimization Settings

| Setting | Coarse A | Coarse B | Refiner |
|---|---:|---:|---:|
| New optimizer steps | 50,000 | 30,000 | 12,000 |
| Downstream / Refiner LR | `5e-5` | `3e-6` | `5e-5` |
| Aggregator LoRA LR | frozen | `1e-6` | frozen |
| Minimum LR | `1e-8` | `1e-8` | `1e-7` |
| Warmup steps | 2,000 | 2,000 | 500 |
| Image budget / GPU | 32 | 20 | 16 |
| Gradient accumulation | 4 | 4 | 4 |
| Save interval | 1,000 | 1,000 | 1,000 |

All stages use AdamW, betas `(0.9,0.95)`, weight decay `0.01`, gradient norm
clipping `1.0`, cosine LR decay after warmup, and bf16 autocast. The Refiner
clears inherited per-group LR overrides; its only optimizer group uses the
Refiner base LR/minimum LR.

The GPU counts in the commands are explicit launch examples. A different
world size changes the effective batch when accumulation and image budget are
unchanged. An optimizer step is not an epoch or a fixed number of images.

## Data Sampling and Losses

Stage A samples DexYCB/HO3D with probabilities `0.5/0.5`.
Stage B and Refiner sample DexYCB/HO3D/OakInk with `0.35/0.35/0.30`.
Sample a dataset first, then a legal view count, then fit the batch to the
per-GPU image budget. These are sampling probabilities, not dataset-size ratios.

| Dataset | Stage A views | Stage B / Refiner views |
|---|---|---|
| DexYCB | `[4,5,6,8]` | `[2,3,4,5,6,8]` |
| HO3D | `[3,4,5,5]` | `[2,3,4,5]` |
| OakInk | not used | `[2,3,4]` |

The repeated 5 in Stage A intentionally increases the frequency of five-view
HO3D batches. Training randomly selects and orders views; evaluation is
deterministic under each fixed-view protocol.

| Loss weight | Coarse A | Coarse B | Refiner |
|---|---:|---:|---:|
| RR vertices / weighted RR joints / 2D joints | `10 / 20 / 2` | same | same |
| Global orient / local pose / betas | `0.02 / 0.02 / 0.005` | `0.001 / 0.001 / 0.0005` | same as B |
| Camera | `1 -> 2` over 5k steps | fixed `2` | `0` |
| Intermediate hand | `0.2` | `0.2` | disabled |
| Bone direction / bone length | `1 / 5` | same | same |
| Finger chain | disabled | disabled | disabled |

Pose uses weighted local rotation geodesic loss. Intermediate hand stage
weights are normalized; 2D supervision is final-stage only across all valid
input views. Joint targets are mesh-derived; visibility and geometry contracts
are unchanged.

Refiner adds direct root UV/log-depth supervision with weights `0.05/0.1`
and pose/betas/root residual regularization of `0.001` each.

## MANO Compatibility

**All three new training configs use `flat_hand_mean: true`.** The inspected
Clean-v3 Stage A checkpoints also have a zero saved MANO hands-mean buffer.
Stage B and Refiner inherit that convention. Warm-start rejects a conflicting
saved mean buffer rather than silently overwriting the model's convention.

The previously published historical model has a nonzero saved MANO mean
buffer despite an old YAML declaring `true`. Its existing
`configs/evaluation.yaml` therefore stays `flat_hand_mean: false`, unchanged.
Do not load that historical model as the initializer of this clean pipeline.

Evaluate the **new** Coarse checkpoints with
`configs/evaluation_clean_coarse.yaml`, and the **new** Coarse+Refiner with
`configs/evaluation_clean.yaml`. These configs only select the appropriate
model/convention; evaluation metrics and mesh-derived joint definitions do
not change.

```bash
CONFIG=configs/evaluation_clean.yaml GPU=0 PROTOCOL=ho3d \
CHECKPOINT=outputs/refiner/checkpoints/checkpoint.pt \
OUTPUT_DIR=outputs/eval_clean/ho3d bash scripts/evaluate.sh
```

## Resume, Smoke, and Outputs

Output roots are separate:

```text
outputs/coarse_stage_a/{checkpoints,tensorboard}/
outputs/coarse_stage_b/{checkpoints,tensorboard}/
outputs/refiner/{checkpoints,tensorboard}/
outputs/logs/  # detached launcher logs and PID files
```

Choose new output roots for ablations. `RESUME` restores training state and
step for the same run; `WARM_START` starts a new stage. Never supply both.
The public inference Safetensors file has no optimizer state and is not an
exact training-resume archive.

Before long training, run unit tests and real-data smoke for each stage after
its prerequisites are ready:

```bash
python -m unittest discover -s tests -v
CUDA_VISIBLE_DEVICES=0 python -m gear_hand.reconstruction.train \
  --config configs/coarse_stage_a.yaml --smoke
CUDA_VISIBLE_DEVICES=0 python -m gear_hand.reconstruction.train \
  --config configs/coarse_stage_b.yaml --smoke \
  --warm-start outputs/coarse_stage_a/checkpoints/checkpoint.pt
CUDA_VISIBLE_DEVICES=0 python -m gear_hand.reconstruction.train \
  --config configs/refiner.yaml --smoke \
  --warm-start outputs/coarse_stage_b/checkpoints/checkpoint.pt
```

Smoke uses isolated in-memory models and does not overwrite source checkpoints.
Launchers detach with `nohup` and report a PID/log path. Check finite losses,
gradient scope, and memory use before leaving a new run running.

New runs seed Python, NumPy, PyTorch, CUDA, and DataLoader workers. Strict
determinism is opt-in. RNG states and worker prefetch queues are not restored
exactly, so a resumed run is not guaranteed bitwise identical to an uninterrupted
run. The release-validation document distinguishes numerical compatibility
checks from full-dataset evaluation and full training.
