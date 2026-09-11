# Training Recipes and Released-Model Provenance

## Two Different Purposes

The configs in this release are **engineering recipes for new experiments**.
They are not a claim that the selected checkpoint was produced by a single
clean run with those settings. Historical models used successive warm starts,
freezing changes, loss-weight ablations, and joint finetuning. Do not label a
new recipe's results as a reproduction of the released scores without evaluation.

The selected Coarse checkpoint finished a 30,000-step joint LoRA/decoder run
on DexYCB, HO3D, and OakInk. It was warm-started from an earlier DPT-memory
Coarse model, not initialized directly from geometry-retargeted LoRA.
The released Ordered-Vertex Refiner then trained for 12,000 steps with the
Coarse model frozen. Refiner layers are [2, 4, 8, 9], with three sampling
scales [37, 74, 148] and confidence-only view aggregation.

## MANO Compatibility

The archived selected checkpoint's config says `flat_hand_mean: true`, but
its saved `mano.layer.th_hands_mean` buffer is nonzero. Loading the full
checkpoint restores that buffer. Therefore the public inference config uses
`flat_hand_mean: false` to reconstruct the same buffer from separately licensed
MANO assets. This is an inference-compatibility requirement, not a new metric
or a correction to the historical training run.

Clean training recipes instead explicitly use `flat_hand_mean: true`.
Warm-start validation rejects an incompatible saved MANO mean buffer, so
training cannot silently switch conventions. Geometry targets still come from
the provided meshes and the same 21-joint regressor/fingertip mapping.

## New Training Pipeline

All commands run from the repository root. Set paths as described in
[data preparation](data.md); install dependencies first. Launchers detach via
`nohup`, report a PID/log, and never delete earlier runs.

1. Geometry-first retargeting: frozen official VGGT base and camera/depth/point
   heads, only aggregator attention qkv/proj LoRA trainable (r=64, alpha=128).
   The supplied recipe uses DexYCB/HO3D equally, 50k steps, AdamW LR 5e-5,
   warmup 2k, min LR 1e-6, bf16. This is a suggested recipe; the final released
   LoRA is further jointly finetuned and is **not** a geometry-only initializer.

   ```bash
   GPUS=0,1,2,3 bash scripts/train_geometry_retargeting.sh
   ```

2. Frozen-LoRA Coarse bootstrap: geometry-only LoRA checkpoint plus newly
   initialized Coarse decoder/heads, DPT-compatible partial initialization for
   memory, 50k steps. LR 5e-5 for downstream groups, warmup 2k, min LR 1e-8.
   Three datasets use ratios 0.35/0.35/0.30. This is separate from the
   historical two-dataset bootstrap experiments.

   ```bash
   CONFIG=configs/reconstruction_bootstrap.yaml GPUS=0,1,2,3 \
     bash scripts/train_reconstruction.sh
   ```

3. Joint Coarse finetuning: warm-start bootstrap **model weights only**;
   optimizer/scheduler/scaler/step start afresh. 30k steps, downstream LR 3e-6,
   LoRA LR 1e-6, warmup 2k, min LR 1e-8. Official non-LoRA weights stay frozen.
   MANO weights become auxiliary terms: orientation=0.001, pose=0.001,
   betas=0.0005. Geometry and finger-aware supervision remain enabled.

   ```bash
   CONFIG=configs/reconstruction_coarse.yaml GPUS=0,1,2,3 \
   WARM_START=outputs/reconstruction_bootstrap/checkpoints/checkpoint.pt \
     bash scripts/train_reconstruction.sh
   ```

4. Refiner-only: freeze the entire Coarse model. Train the Ordered-Vertex
   residual head, layer-scale gates, view confidence, and sampling pyramid.
   12k steps, LR 5e-5, warmup 500, min LR 1e-7, image budget 16/GPU.

   ```bash
   CONFIG=configs/reconstruction_refiner.yaml GPUS=0,1,2,3 \
   WARM_START=outputs/reconstruction_coarse/checkpoints/checkpoint.pt \
     bash scripts/train_reconstruction.sh
   ```

   To train a new Refiner on the historical released full Coarse checkpoint,
   use `configs/reconstruction_refiner_released_coarse.yaml` instead, which
   matches its effective MANO mean-buffer convention.

## Batch Budget and Resume

Coarse recipes use image budget 20/GPU and 4 gradient accumulation microsteps.
The sampler chooses a dataset first, then a legal view count for that dataset,
then the per-GPU batch fitting that image budget. Ratios are sampling
probabilities, not a concatenated dataset's size fractions.
Changing GPU count changes the effective batch; it is not an equivalent run.

`RESUME=.../checkpoint.pt` restores model, optimizer, scheduler, scaler, and
step and requires identical model structure. `WARM_START=...` restores model
weights with completeness/convention checks and starts a new optimizer run.
Never use both. Choose a fresh `project.output_root` for new ablations.
Checkpoints use temporary-file replacement to reduce partial-write risk.

New runs seed Python, NumPy, PyTorch, CUDA, and DataLoader workers. Strict
deterministic algorithms are opt-in (`training.deterministic: true`), may be
unsupported for some CUDA operators, and can be slower. RNG states and worker
prefetch queues are not restored exactly; a resumed run is **not guaranteed
bitwise identical** to uninterrupted training. Historical runs did not
necessarily use this expanded seeding policy.

## Smoke and Tests

```bash
python -m unittest discover -s tests -v
CUDA_VISIBLE_DEVICES=0 python -m gear_hand.reconstruction.train \
  --config configs/reconstruction_refiner.yaml --smoke \
  --warm-start outputs/reconstruction_coarse/checkpoints/checkpoint.pt
CUDA_VISIBLE_DEVICES=0 python -m gear_hand.geometry_retargeting.train \
  --config configs/geometry_retargeting_virtualcrop.yaml --smoke-forward-backward
```

Smoke commands use real configured data/assets and do not save model weights.
They run optimizer updates on an isolated in-memory model, not the source checkpoint.
