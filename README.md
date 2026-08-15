# GEAR-Hand

**Geometry-First Adaptation and Mesh-Aligned Refinement for Calibration-Free
Multi-View 3D Hand Reconstruction**

[Model weights](https://huggingface.co/hapichick/GEAR-Hand) | Paper link coming with the arXiv release

GEAR-Hand reconstructs a MANO hand from uncalibrated multi-view hand crops. It
first retargets VGGT to the centered hand-crop camera domain using camera,
depth, and point-map geometry, then predicts a structured Coarse hand and
applies an ordered-vertex, mesh-aligned Refiner. The released model does not
require ground-truth camera calibration at inference time.

## Results

Fixed-view evaluation uses 8 views for DexYCB, 5 for HO3D, and 4 for OakInk.
All 3D errors are in millimeters. Joints are derived from MANO vertices using
the same regressor and fingertip convention for prediction and ground truth.

| Dataset | RR-MPJPE | RR-MPVPE | PA-MPJPE | PA-MPVPE |
|---|---:|---:|---:|---:|
| DexYCB | 6.92 | 6.83 | 3.96 | 3.87 |
| HO3D | 10.77 | 10.71 | 4.96 | 5.40 |
| OakInk | 8.81 | 8.85 | 4.65 | 4.79 |

The inference release contains 96.94M learned parameters: 18.87M final
aggregator LoRA parameters, 68.15M Coarse decoder parameters, and 9.92M Refiner
parameters. Frozen official VGGT parameters and MANO assets are not included in
that count or in the released weight files.

## Method

### 1. Geometry-first VGGT retargeting

The preprocessing builds a `518 x 518` virtual camera crop with principal point
fixed at `(259, 259)`. RGB, metric depth, camera extrinsics, and first-view
point maps share this projective contract. Rank-64 LoRA modules are injected
only into aggregator attention `qkv` and `proj`. The official VGGT camera,
depth, and point heads remain frozen but preserve the gradient path from their
geometry losses to the aggregator LoRA parameters.

### 2. Structured Coarse reconstruction

The Coarse stage reads VGGT layers `[4, 11, 17, 23]` through DPT-style
top-down memory fusion. Four structured interaction blocks update fixed-identity
hand tokens and all-view camera tokens. The hand tokens predict global
orientation, 15 local MANO rotations, shape, and wrist UV/depth; the camera
branch predicts the multi-view camera representation.

### 3. Ordered-vertex mesh-aligned refinement

The Refiner reads VGGT layers `[2, 4, 8, 9]` at learned `37/74/148` scales.
Coarse MANO vertices are projected into every valid view and sampled with
`grid_sample`. Independent sigmoid hierarchy gates combine layer-scale
responses without softmax competition. Confidence-only view fusion retains an
ordered feature for each of the 778 MANO vertices. `OrderedVertexResidualHead`
then predicts additive 6D pose, shape, and wrist UV/log-depth residuals. It does
not predict a camera residual.

## Repository layout

```text
configs/
  geometry_retargeting_virtualcrop.yaml
  reconstruction_coarse.yaml
  reconstruction_refiner.yaml
gear_hand/
  geometry_retargeting/   centered virtual crop and geometry retargeting
  reconstruction/         Coarse model, Refiner, losses, data, train, and eval
  checkpoint.py           training-checkpoint and Safetensors release loader
scripts/
  train_geometry_retargeting.sh
  train_reconstruction.sh
  evaluate.sh
vggt/                      VGGT code required by GEAR-Hand
third_party_licenses/
  VGGT-LICENSE.txt
```

## Installation

Python 3.10 or newer is recommended. Install a PyTorch/torchvision build that
matches the local CUDA driver first, then install this repository:

```bash
pip install -e .
```

The public inference loader requires `safetensors`; it is included in the
project dependencies.

## Required external assets

The following assets are intentionally not included.

### Official VGGT checkpoint

Download the original non-commercial checkpoint from
[`facebook/VGGT-1B`](https://huggingface.co/facebook/VGGT-1B), or the separately
licensed commercial checkpoint from
[`facebook/VGGT-1B-Commercial`](https://huggingface.co/facebook/VGGT-1B-Commercial).
For the original checkpoint:

```bash
hf download facebook/VGGT-1B model.pt --local-dir checkpoints/vggt_download
cp checkpoints/vggt_download/model.pt checkpoints/vggt.pt
```

Set `model.official_checkpoint_path` in the reconstruction config to that local
file. Checkpoint use remains governed by the applicable VGGT terms.

### MANO

Obtain MANO from the [official MANO website](https://mano.is.tue.mpg.de/), then
place the licensed model assets under:

```text
assets/mano_v1_2/
```

Set `mano.assets_root` if a different location is used. GEAR-Hand uses
`flat_hand_mean: true`; changing this convention invalidates the released MANO
parameter heads.

### Datasets

Reconstruction expects the POEM-v2 multi-view WebDataset layout. A typical
local tree is:

```text
data/POEM-v2/dataset_tars/
  DexYCB_mv/
  HO3D_mv/
  HO3D_mv_test/
  Oakink_mv/
```

Update `data.roots` in the selected config. Dataset images, labels, and MANO
fits are governed by their original licenses and are not redistributed here.

Geometry-first retargeting additionally requires extracted DexYCB/HO3D RGB,
depth, calibration, and metadata paths listed in
`configs/geometry_retargeting_virtualcrop.yaml`.

## Download GEAR-Hand weights

Download the inference-only release from Hugging Face:

```bash
hf download hapichick/GEAR-Hand --local-dir checkpoints/gear_hand
```

The release contains:

| File | Contents | Approx. size |
|---|---|---:|
| `weights/final_lora.safetensors` | final jointly fine-tuned VGGT aggregator LoRA | 75.5 MB |
| `weights/coarse_decoder.safetensors` | DPT memory, structured decoder, camera and MANO heads | 272.6 MB |
| `weights/refiner.safetensors` | ordered-vertex mesh-aligned Refiner | 39.7 MB |

These three files are merged in memory by `gear_hand.checkpoint`; no conversion
to a pickle-based checkpoint is required. The loader also migrates the legacy
`refiner.vertex_token_head.*` tensor prefix to the public
`refiner.residual_head.*` name without changing tensor values.

The Hugging Face repository may remain private until the public release. In
that case, authenticate with `hf auth login` before downloading.

## Evaluation

First update these paths in `configs/reconstruction_refiner.yaml`:

```yaml
model:
  official_checkpoint_path: checkpoints/vggt.pt
mano:
  assets_root: assets/mano_v1_2
data:
  roots:
    dexycb_mv: /path/to/DexYCB_mv
    ho3d_mv: /path/to/HO3D_mv
    ho3d_mv_test: /path/to/HO3D_mv_test
    oakink_mv: /path/to/Oakink_mv
```

Run all three fixed-view protocols by passing the downloaded release directory,
not an individual component file:

```bash
GPU=0 \
CONFIG=configs/reconstruction_refiner.yaml \
CHECKPOINT=checkpoints/gear_hand \
PROTOCOL=all3 \
OUTPUT_DIR=outputs/eval/gear_hand \
bash scripts/evaluate.sh
```

For a short loader/data check:

```bash
CUDA_VISIBLE_DEVICES=0 python -m gear_hand.reconstruction.eval \
  --config configs/reconstruction_refiner.yaml \
  --checkpoint checkpoints/gear_hand \
  --protocol ho3d \
  --max-samples 20 \
  --output-dir outputs/eval/smoke
```

The evaluator reports RR-MPJPE, RR-MPVPE, PA-MPJPE, PA-MPVPE, PCK AUC,
absolute diagnostic errors, and crop-space 2D diagnostics. Evaluation is
deterministic: no augmentation, no random view subset, and no random view
ordering are used. A trusted full `checkpoint.pt` remains supported for local
research runs, but public distribution uses Safetensors.

## Training

The release includes the configurations and entry points used by the two
training stages. Paths must be updated before use.

Geometry-first retargeting:

```bash
GPUS=0,1,2,3 \
CONFIG=configs/geometry_retargeting_virtualcrop.yaml \
bash scripts/train_geometry_retargeting.sh
```

Coarse reconstruction from a retargeted LoRA checkpoint:

```bash
GPUS=0,1,2,3 \
CONFIG=configs/reconstruction_coarse.yaml \
bash scripts/train_reconstruction.sh
```

Refiner-only training from a completed Coarse checkpoint:

```bash
GPUS=0,1,2,3 \
CONFIG=configs/reconstruction_refiner.yaml \
WARM_START=outputs/reconstruction_coarse/checkpoints/checkpoint.pt \
bash scripts/train_reconstruction.sh
```

`RESUME` restores model, optimizer, scheduler, scaler, step, and dynamic
image-budget sampling state from a trusted training checkpoint. `WARM_START`
loads model tensors only and starts a fresh optimization schedule.

## Coordinate and metric conventions

- Predictions and targets are expressed in the first input-camera frame.
- The virtual crop uses a centered principal point and updates camera geometry
  consistently across all views.
- Predicted and target 21-joint sets are both derived from MANO vertices.
- RR vertex alignment uses the wrist/root joint, not a vertex centroid.
- PA-MPVPE estimates its similarity transform from vertices.
- Absolute depth and 2D errors are diagnostics; RR and PA metrics are the main
  calibration-free measures.

## Reproducibility

Training view count and view order are randomized. Dataset sampling derives its
per-sample generator from the configured seed, epoch, index, and rank. The
release does not force globally deterministic CUDA kernels, so exact bitwise
replication may depend on the PyTorch and CUDA stack. Released configurations
use bfloat16 mixed precision.

## License

Original GEAR-Hand code is released under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/legalcode.en),
matching the GEAR-Hand model-weight license. The `vggt/` directory remains
under the separate [VGGT License](https://github.com/facebookresearch/vggt/blob/main/LICENSE.txt),
whose text is included at `third_party_licenses/VGGT-LICENSE.txt`. See
`NOTICE.md` for scope and third-party asset exclusions.

## Citation

The BibTeX entry will be added when the arXiv preprint is public.
