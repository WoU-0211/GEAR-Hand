# GEAR-Hand

**Geometry-First Adaptation and Mesh-Aligned Refinement for Calibration-Free Multi-View 3D Hand Reconstruction**

GEAR-Hand estimates a shared 3D hand mesh and per-view cameras from synchronized RGB images without camera calibration.

[Model weights](https://huggingface.co/hapichick/GEAR-Hand) | [Data preparation](docs/data.md) | [Training guide](docs/training.md)

## Installation

Use Python 3.10 and install PyTorch and torchvision for your CUDA version.

```bash
git clone https://github.com/WoU-0211/GEAR-Hand.git
cd GEAR-Hand
pip install -e .
```

## Evaluation

Prepare [MANO v1.2](https://mano.is.tue.mpg.de/) and the [POEM-v2 test sets](docs/data.md).
Set their paths in [evaluation.yaml](configs/evaluation.yaml). The released model includes VGGT.

```bash
hf download hapichick/GEAR-Hand model.safetensors weights_manifest.json \
  --local-dir checkpoints/gear_hand
CHECKPOINT=checkpoints/gear_hand PROTOCOL=dexycb bash scripts/evaluate.sh
```

Set `PROTOCOL` to `dexycb`, `ho3d`, or `oakink`. Set `BATCH_SIZE=1` for lower GPU memory usage. Metrics and per-sample errors are saved to `outputs/eval/checkpoint/`.

## Training

Prepare the [training data and VGGT weights](docs/data.md), then run:

```bash
bash scripts/train.sh
```

The script runs geometry adaptation, Coarse A, Coarse B, and refinement in sequence.
See the [training guide](docs/training.md) for GPU selection, checkpoints, and evaluation of newly trained models.

## Results

Full test sets, all views, released checkpoint. Errors are in millimeters (lower is better).
RR uses the wrist as the origin. PA fits separate Procrustes alignments for joints and vertices.

| Dataset | Samples | Views | RR-MPJPE | RR-MPVPE | PA-MPJPE | PA-MPVPE |
|---|---:|---:|---:|---:|---:|---:|
| DexYCB | 4,951 | 8 | 6.92 | 6.83 | 3.96 | 3.87 |
| HO3D | 2,706 | 5 | 10.77 | 10.71 | 4.96 | 5.40 |
| OakInk | 21,352 | 4 | 8.81 | 8.85 | 4.65 | 4.79 |

## License

GEAR-Hand code and learned additions: [CC BY-NC 4.0](LICENSE).
VGGT code and weights: [VGGT License](third_party_licenses/VGGT-LICENSE.txt).
See [NOTICE](NOTICE.md) for third-party terms.
