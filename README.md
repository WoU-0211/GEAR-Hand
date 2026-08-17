# GEAR-Hand

**Geometry-First Adaptation and Mesh-Aligned Refinement for Calibration-Free
Multi-View 3D Hand Reconstruction**

GEAR-Hand reconstructs a MANO hand from uncalibrated multi-view hand crops.

**arXiv:** coming soon
**Model weights:** [Hugging Face](https://huggingface.co/hapichick/GEAR-Hand)

## Installation

Python 3.10 or newer is recommended. Install a PyTorch and torchvision build
that matches your CUDA environment, then install GEAR-Hand:

```bash
git clone https://github.com/WoU-0211/GEAR-Hand.git
cd GEAR-Hand
pip install -e .
```

The official VGGT checkpoint and licensed MANO assets are not included in this
repository. Their locations are configured in `configs/evaluation.yaml`.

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

GEAR-Hand uses `flat_hand_mean: true`. A different MANO mean-pose convention is
not compatible with the released parameter heads.

### GEAR-Hand weights

Download the inference release from
[`hapichick/GEAR-Hand`](https://huggingface.co/hapichick/GEAR-Hand):

```bash
hf download hapichick/GEAR-Hand --local-dir checkpoints/gear_hand
```

The release directory contains:

| File | Contents |
|---|---|
| `weights/final_lora.safetensors` | final VGGT aggregator LoRA |
| `weights/coarse_decoder.safetensors` | Coarse decoder and prediction heads |
| `weights/refiner.safetensors` | mesh-aligned Refiner |

Pass the release directory to the evaluator. The three Safetensors files are
validated and merged in memory by `gear_hand.checkpoint`.

## Evaluation

Set the VGGT, MANO, and dataset paths in `configs/evaluation.yaml`, then run:

```bash
GPU=0 \
CHECKPOINT=checkpoints/gear_hand \
PROTOCOL=all3 \
OUTPUT_DIR=outputs/eval/gear_hand \
bash scripts/evaluate.sh
```

Use `dexycb`, `ho3d`, or `oakink` to evaluate one dataset. The `all` protocol
evaluates DexYCB and HO3D, while `all3` evaluates DexYCB, HO3D, and OakInk.

Optional quick check on 20 HO3D samples:

```bash
CUDA_VISIBLE_DEVICES=0 python -m gear_hand.reconstruction.eval \
  --config configs/evaluation.yaml \
  --checkpoint checkpoints/gear_hand \
  --protocol ho3d \
  --max-samples 20 \
  --output-dir outputs/eval/smoke
```

The evaluator reports RR-MPJPE, RR-MPVPE, PA-MPJPE, PA-MPVPE, PCK AUC, and
diagnostic absolute and crop-space 2D errors. Predicted and target 21-joint
sets are both derived from MANO vertices using the same regressor and fingertip
convention.

## Training

Training code and complete training recipes will be released after paper
acceptance.

## License

Original GEAR-Hand code and released model weights are licensed under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/legalcode.en).
The bundled `vggt/` code remains under the separate VGGT License, reproduced in
`third_party_licenses/VGGT-LICENSE.txt`. See `NOTICE.md` for license scope and
third-party asset exclusions.

## Citation

The BibTeX entry will be added when the arXiv preprint is public.
