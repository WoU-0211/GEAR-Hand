# GEAR-Hand

**Geometry-First Adaptation and Mesh-Aligned Refinement for Calibration-Free
Multi-View 3D Hand Reconstruction**

GEAR-Hand reconstructs a MANO hand from uncalibrated multi-view hand crops.

**arXiv:** coming soon
**Model weights:** [Hugging Face](https://huggingface.co/hapichick/GEAR-Hand)

## Installation

Python 3.10 is recommended for the tested MANO/chumpy stack. Install a PyTorch and torchvision build
that matches your CUDA environment, then install GEAR-Hand:

```bash
git clone https://github.com/WoU-0211/GEAR-Hand.git
cd GEAR-Hand
pip install -e .
```

Licensed MANO assets are not included. The full inference checkpoint already
contains VGGT, LoRA, Coarse, and Refiner weights. Fresh geometry retargeting
still requires the separately obtained official VGGT initializer.

Training additionally requires TensorBoard. The package installs manotorch
from its official Git repository. CUDA/PyTorch builds should be selected for
your GPU rather than copied from a different machine. See
[data preparation](docs/data.md) and [training recipes](docs/training.md).

## Dataset

Evaluation uses the POEM-v2 multi-view WebDataset layout. Prepare the desired
test splits with the following directory structure:

```text
data/POEM-v2/dataset_tars/
  DexYCB_mv/
  HO3D_mv_test/
  Oakink_mv/
```

Then update `data.roots` in `configs/evaluation.yaml`. The evaluator uses the
fixed-view protocols reported in the paper: 8 views for DexYCB, 5 views for
HO3D, and 4 views for OakInk. Evaluation disables augmentation, random view
subsets, and random view ordering.

Dataset images, annotations, and MANO fits are governed by their original
licenses and are not redistributed by this repository.

## Checkpoint

### Official VGGT checkpoint

Download an official VGGT checkpoint and place it at:

```text
checkpoints/vggt.pt
```

For example, the original non-commercial checkpoint is available from
[`facebook/VGGT-1B`](https://huggingface.co/facebook/VGGT-1B). Checkpoint use
remains governed by the applicable VGGT license.

### MANO assets

Obtain MANO from the [official MANO website](https://mano.is.tue.mpg.de/) and
place the licensed model files under:

```text
assets/mano_v1_2/
```

The released checkpoint's actual saved MANO buffer uses the learned mean-pose convention
(`flat_hand_mean: false`). A different MANO mean-pose convention is not
compatible with the released parameter heads. Historical YAML metadata alone
is not sufficient to determine this: see [the compatibility note](docs/training.md#mano-compatibility).

### GEAR-Hand weights

Download the inference release from
[`hapichick/GEAR-Hand`](https://huggingface.co/hapichick/GEAR-Hand):

```bash
hf download hapichick/GEAR-Hand --local-dir checkpoints/gear_hand
```

The release directory contains a **single complete model file**, not shards:

| File | Contents |
|---|---|
| `model.safetensors` | VGGT base + final LoRA + Coarse + Ordered-Vertex Refiner |
| `weights_manifest.json` | checkpoint identity, parameter counts, MANO convention |
| `checksums.sha256` | SHA-256 integrity check |

Pass the release directory or `model.safetensors` to the evaluator.
`gear_hand.checkpoint` validates model completeness and the MANO convention.
The single weight file includes frozen VGGT tensors but excludes licensed
MANO buffers and optimizer/scheduler/scaler state.

## Evaluation

Set the MANO and dataset paths in `configs/evaluation.yaml`, then run:

```bash
GPU=0 \
CHECKPOINT=checkpoints/gear_hand \
PROTOCOL=dexycb \
OUTPUT_DIR=outputs/eval/dexycb \
bash scripts/evaluate.sh
```

Set `PROTOCOL` to `dexycb`, `ho3d`, or `oakink` and evaluate each dataset
separately.

The same evaluator accepts a **trusted complete training checkpoint** by setting
`CHECKPOINT=path/to/checkpoint.pt`. It loads VGGT, LoRA, Coarse, and Refiner model
state, not just the Refiner weights. Supported PyTorch container keys are
`model`, `model_state`, and `state_dict`; legacy Refiner names are migrated
without changing tensor values. The config must match the checkpoint's model
structure and MANO convention. A Coarse-only checkpoint needs a Coarse-only
config, not the default Coarse+Refiner evaluation config.

The full Safetensors release additionally checks that all non-MANO model
tensors are present. Neither format's evaluation uses or updates optimizer,
scheduler, or scaler state.

The evaluator reports RR-MPJPE, RR-MPVPE, PA-MPJPE, PA-MPVPE, PCK AUC, and
diagnostic absolute and crop-space 2D errors. Predicted and target 21-joint
sets are both derived from MANO vertices using the same regressor and fingertip
convention.

## Training

The training workflow starts from **geometry-retargeted LoRA**, not a trained
Coarse decoder: clean Coarse Stage A, joint Stage B, then a new frozen-Coarse
Ordered-Vertex Refiner. The former Tiny-MANO warm-start training recipes have
been removed.

| Stage | Config | Steps | Trainable components |
|---|---|---:|---|
| Coarse A | `configs/coarse_stage_a.yaml` | 50,000 | New DPT memory, GGC, camera and hand heads; LoRA frozen |
| Coarse B | `configs/coarse_stage_b.yaml` | 30,000 | Aggregator LoRA plus all Coarse modules |
| Refiner | `configs/refiner.yaml` | 12,000 | Three-scale sampling pyramid, gates, view confidence, Ordered-Vertex residual head |

Stage A uses uniform downstream LR `5e-5`, DexYCB/HO3D `0.5/0.5`;
Stage B uses LoRA LR `1e-6`, downstream LR `3e-6`, and
DexYCB/HO3D/OakInk `0.35/0.35/0.30`. Refiner LR is `5e-5`.
See [training commands, hyperparameters, and initializer requirements](docs/training.md).
Geometry-retargeting and complete preprocessing code remain included.

**These are clean training recipes, not the historical training chain of the
published checkpoint.** Do not attribute the archived scores below to a new
run without evaluation. All new training stages use `flat_hand_mean: true`;
evaluate their outputs with `evaluation_clean.yaml` (or
`evaluation_clean_coarse.yaml`). The published historical model continues to
use the unchanged `evaluation.yaml` and its saved MANO convention.

| Module | Implementation |
|---|---|
| Centered virtual camera crop, depth/point targets | `gear_hand/geometry_retargeting/` |
| Multiview WDS sampling and first-view supervision | `gear_hand/reconstruction/data_wds.py` |
| DPT-style memory and structured Coarse decoder | `dpt_memory.py`, `model.py` |
| Mesh sampling, layer-scale gates, view confidence | `refiner.py` |
| Ordered-vertex residual MANO parameter head | `OrderedVertexResidualHead` in `refiner.py` |
| Checkpoint migration, strict loading, export | `gear_hand/checkpoint.py`, `gear_hand/export.py` |

New config inheritance uses `extends` relative to the config file. Dataset and
asset paths are resolved from the repository working directory. Each stage
writes to a separate output directory; no datasets or trained models are in Git.

## Released Results

These are **archived full-evaluation results**, not a new retraining with the
packaged code. Units below are millimeters.

| Dataset | Views | Samples | RR-MPJPE | RR-MPVPE | PA-MPJPE | PA-MPVPE |
|---|---:|---:|---:|---:|---:|---:|
| DexYCB | 8 | 4,951 | 6.9162 | 6.8341 | 3.9598 | 3.8723 |
| HO3D | 5 | 2,706 | 10.7728 | 10.7126 | 4.9600 | 5.3966 |
| OakInk | 4 | 21,352 | 8.8118 | 8.8522 | 4.6464 | 4.7933 |

The learned components contain 18,874,368 LoRA, 68,153,132 Coarse, and
9,917,193 Refiner parameters (96,944,693 total). These are not all trained
simultaneously in Refiner-only training. Frozen VGGT weights are included in
the complete release; licensed MANO assets must be obtained separately.

See [release validation](docs/release_validation.md) for the tested environment,
checkpoint identity, and the scope of numerical compatibility checks.

## License

Original GEAR-Hand code and our learned additions are licensed under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/legalcode.en).
The bundled `vggt/` code and VGGT weights in the full model remain subject to the separate VGGT License, reproduced in
`third_party_licenses/VGGT-LICENSE.txt`. See `NOTICE.md` for license scope and
third-party asset exclusions.

## Citation

The BibTeX entry will be added when the arXiv preprint is public.
