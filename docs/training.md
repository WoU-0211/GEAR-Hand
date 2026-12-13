# Training

Install the package and prepare [the RGB-D data, multiview shards, VGGT and MANO](data.md).
From the repository root, run:

```bash
bash scripts/train.sh
```

The four stages run in the foreground, in order. Each stage writes a resolved config,
a log, TensorBoard events and checkpoints under `outputs/pipeline/`.

| Stage | GPUs | Steps | Trainable components | Learning rate |
|---|---:|---:|---|---|
| [Geometry](../configs/geometry_retargeting_virtualcrop.yaml) | 4 | 50,000 | VGGT attention LoRA | 5e-5 |
| [Coarse A](../configs/coarse_stage_a.yaml) | 4 | 50,000 | Memory, decoder, camera and hand heads | 5e-5 |
| [Coarse B](../configs/coarse_stage_b.yaml) | 2 | 30,000 | Coarse A modules and LoRA | 3e-6 / 1e-6 |
| [Refiner](../configs/refiner.yaml) | 1 | 12,000 | Ordered-Vertex Refiner | 5e-5 |

Geometry and Coarse A use DexYCB and HO3D equally. Coarse B and the Refiner
sample DexYCB, HO3D and OakInk with probabilities 0.35, 0.35 and 0.30.

Coarse A loads the geometry stage's `checkpoints/lora.pt` and the original VGGT
weights. Coarse B and the Refiner each load the preceding model with a new
optimizer and step counter. A failed stage stops the pipeline.

## Options

```bash
bash scripts/train.sh --dry-run
GPUS=0,1 RUN_DIR=outputs/experiment_02 bash scripts/train.sh
```

The dry run prints commands without reading datasets or starting training.
Choose a fresh run directory. `GPUS` sets the same devices for all stages;
changing the device count changes the effective batch size.
To resume a single reconstruction stage in the background, use its resolved config:

```bash
CONFIG=outputs/pipeline/coarse_stage_b.yaml GPUS=0,1 \
RESUME=outputs/pipeline/coarse_stage_b/checkpoints/checkpoint.pt \
  bash scripts/train_reconstruction.sh
```

## MANO Compatibility

For a newly trained Refiner, use the zero-mean MANO convention
(`flat_hand_mean: true`). For Coarse-only checkpoints, use
[evaluation_clean_coarse.yaml](../configs/evaluation_clean_coarse.yaml).

```bash
CONFIG=configs/evaluation_clean.yaml PROTOCOL=dexycb \
CHECKPOINT=outputs/pipeline/refiner/checkpoints/checkpoint.pt \
OUTPUT_DIR=outputs/eval/trained bash scripts/evaluate.sh
```

For the [released model](https://huggingface.co/hapichick/GEAR-Hand), use
[evaluation.yaml](../configs/evaluation.yaml) with `flat_hand_mean: false`.
See the [full test results](../README.md#results) for the sample and view counts.
