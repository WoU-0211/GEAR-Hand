# Validated Coarse and Refiner Training

## Scope and Provenance

This guide documents only the two final training stages associated with the
released model. Their settings were checked against the archived run configs:

- Coarse: `baseline_hggt_mlp_virtualcrop_dexho3doakfull_loraft_30k_s1`.
- Refiner: `baseline_hggt_mlp_virtualcrop_dexho3doakfull_refiner_v2_vertexgated_confonly_vertextoken_s1`.

The Coarse stage was warm-started from
`baseline_hggt_mlp_virtualcrop_dptbalanced_tinymano_aggressive_s1`.
That initializer already contained a trained Coarse decoder and retargeted
LoRA; it was **not** geometry-only LoRA plus a randomly initialized decoder.
Its earlier training history is not reproduced by these two commands.
The complete released model contains the final Coarse state unchanged by
Refiner-only training, not the earlier Tiny-MANO initializer.

The configs below preserve the archived loss/optimizer settings, with relative
paths, normalized module names, explicit checkpoint initialization, and the
effective MANO convention. Seed handling and strict checkpoint checks in this
release are engineering improvements. A new run is not guaranteed to reproduce
the archived scores exactly; evaluate it before reporting results.

Geometry-retargeting code, preprocessing, and alternative clean-training
configs remain available, but their training instructions are intentionally
outside this guide. They must not be presented as the historical source of
the released scores.

## MANO Compatibility

The archived selected checkpoint's config says `flat_hand_mean: true`, but
its saved `mano.layer.th_hands_mean` buffer is nonzero. Loading the full
checkpoint restores that buffer. The validated configs explicitly use
`flat_hand_mean: false` to reconstruct the same saved convention from separately
licensed MANO assets. This is a checkpoint-compatibility requirement, not a
change to mesh-derived geometry targets or evaluation metrics.

Warm-start validation rejects an incompatible saved mean buffer. Do not change
this option to train a historical parameter head under a different convention.
Other clean-training configs use `flat_hand_mean: true`; they are separate
experiments and are not interchangeable with these validated recipes.

## Required Inputs

Run commands from the repository root after installation and
[data preparation](data.md). Set the dataset roots and MANO asset path in the
configs. Example local aliases for the **trusted full training checkpoints**:

```text
checkpoints/tinymano_coarse/checkpoint.pt  # historical Tiny-MANO initializer
checkpoints/coarse_final/checkpoint.pt    # final three-dataset 30k Coarse
```

These `.pt` files must contain the full VGGT base, LoRA, and Coarse state.
The validated configs intentionally do not load an additional official VGGT
file or a separate LoRA file. **Always supply WARM_START or RESUME**; do not
launch these configs without pretrained weights. The Tiny-MANO initializer is
not distributed inside the final inference checkpoint.

## Coarse Joint Finetuning

Use `configs/reconstruction_coarse_validated.yaml` to reproduce the final
Coarse stage's settings. Load Tiny-MANO **model weights only**, reset optimizer,
scheduler, scaler, and step, and train for 30,000 new optimizer steps.

Train aggregator attention LoRA (`r=64`, `alpha=128`), DPT memory, GGC, camera
head, and hand head. Official non-LoRA VGGT tensors stay frozen.

| Setting | Value |
|---|---|
| AdamW base/downstream LR | `3e-6` |
| Aggregator LoRA LR | `1e-6` |
| Minimum LR (all groups) | `1e-8` |
| Warmup | 2,000 steps, followed by cosine decay |
| AdamW betas / weight decay | `(0.9, 0.95)` / `0.01` |
| Gradient clipping | `1.0` |
| Image budget / GPU | 20 |
| Gradient accumulation | 4 |
| Precision | bf16 autocast |
| Save interval | 1,000 steps |

Main loss weights: vertices `10`, joint3D `20`, joint2D `2`, global orientation
`0.001`, local pose `0.001`, betas `0.0005`. The archived camera schedule ramps
from `1` to `2` over the first 1,000 steps, then stays at `2`. This differs from
the fixed-camera-weight alternative in `reconstruction_coarse.yaml`.
Normalized intermediate hand supervision has weight `0.2`; 2D supervision is
final-stage only and includes all valid input views. Weighted joints, bone
direction, and bone length remain enabled; finger chain remains disabled.

Example two-GPU launch:

```bash
CONFIG=configs/reconstruction_coarse_validated.yaml GPUS=0,1 \
WARM_START=checkpoints/tinymano_coarse/checkpoint.pt \
  bash scripts/train_reconstruction.sh
```

The output is `outputs/coarse_validated/`. Do not use the final 30k Coarse
checkpoint as the input and call another 30k continuation the same experiment.

## Ordered-Vertex Refiner

Use `configs/reconstruction_refiner_validated.yaml`. Freeze VGGT including
LoRA, DPT memory, GGC, camera head, and hand head. Train only the Refiner for
12,000 optimizer steps, starting a new optimizer/scheduler/scaler.

- Feature layers `[2, 4, 8, 9]`, scales `[37, 74, 148]`.
- Dense sampling at 778 projected MANO vertices.
- Layer-scale sigmoid gates and **confidence-only** view aggregation.
- `OrderedVertexResidualHead`: ordered `[B, 778, 128]` vertex features,
  bottleneck dimension 16, no global mean/max pooling head.
- Additive 6D pose, shape, and wrist/root residuals; no camera residual.

| Setting | Value |
|---|---|
| AdamW LR / minimum LR | `5e-5` / `1e-7` |
| Warmup | 500 steps, followed by cosine decay |
| AdamW betas / weight decay | `(0.9, 0.95)` / `0.01` |
| Gradient clipping | `1.0` |
| Image budget / GPU | 16 |
| Gradient accumulation | 4 |
| Precision | bf16 autocast |
| Save interval | 1,000 steps |

Refined geometry uses the same principal weights as Coarse. Camera loss is
`0` and intermediate Coarse hand supervision is disabled. Direct root UV and
log-depth weights are `0.05` and `0.1`; pose, shape, and root residual
regularization weights are each `0.001`. MANO parameter weights remain
`0.001 / 0.001 / 0.0005`.

Example single-GPU launch on the archived final Coarse checkpoint:

```bash
CONFIG=configs/reconstruction_refiner_validated.yaml GPUS=0 \
WARM_START=checkpoints/coarse_final/checkpoint.pt \
  bash scripts/train_reconstruction.sh
```

For the new Coarse run above, use
`WARM_START=outputs/coarse_validated/checkpoints/checkpoint.pt` instead.
The output is `outputs/refiner_validated/`. `refiner.*` is explicitly excluded
from warm-start so an accidentally supplied Coarse+Refiner checkpoint cannot
silently initialize the new Refiner from an already trained head.

## Sampling, Resume, and Verification

Both stages sample datasets with probabilities DexYCB `0.35`, HO3D `0.35`,
OakInk `0.30`. A dataset is sampled first, then a legal number of views:
DexYCB `[2,3,4,5,6,8]`, HO3D `[2,3,4,5]`, OakInk `[2,3,4]`.
The dynamic batch fits the image budget; ratios are sampling probabilities,
not dataset-size fractions. Training randomly selects and orders views;
evaluation uses deterministic fixed-view protocols.

The GPU assignments above are launch examples, not evidence of an unchanged
historical world size across restarts. Changing GPU count changes effective
batch size when image budget and accumulation are unchanged.

`RESUME=.../checkpoint.pt` restores training state and step for the same run.
`WARM_START=...` loads model weights for a new run. Never use both. Use a fresh
`project.output_root` and TensorBoard path for new experiments. A public
`model.safetensors` is sufficient for full inference, but has no optimizer
state and cannot provide an exact training resume.

```bash
python -m unittest discover -s tests -v
CUDA_VISIBLE_DEVICES=0 python -m gear_hand.reconstruction.train \
  --config configs/reconstruction_refiner_validated.yaml --smoke \
  --warm-start checkpoints/coarse_final/checkpoint.pt
```

Smoke uses real data/assets and an isolated in-memory model; it does not
overwrite the input checkpoint. Launchers detach with `nohup` and report a
PID/log path. Check gradient-scope diagnostics before leaving a new run running.

New runs seed Python, NumPy, PyTorch, CUDA, and DataLoader workers. Strict
deterministic algorithms are opt-in and may be slower or unsupported. RNG
states and worker prefetch queues are not restored exactly; resumed runs are
not guaranteed bitwise identical to uninterrupted runs.
