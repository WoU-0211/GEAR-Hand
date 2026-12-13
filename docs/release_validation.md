# Inference Model

The [reported results](../README.md#results) are from the original full test runs.
The release includes VGGT, LoRA, the Coarse model and the Ordered-Vertex Refiner.
Supply MANO separately and keep `model.safetensors` and `weights_manifest.json`
in the same directory.

Use [evaluation.yaml](../configs/evaluation.yaml) for this checkpoint. Its MANO
layer uses a nonzero mean pose. The [training recipe](training.md) initializes
new reconstruction modules with a zero mean pose and uses a separate evaluation
configuration.

## Evaluation Protocol

The launcher uses all available test views, BF16 autocast on CUDA and no loader workers.

| Dataset | Samples | Views | Initial batch size |
|---|---:|---:|---:|
| DexYCB | 4,951 | 8 | 4 |
| HO3D | 2,706 | 5 | 8 |
| OakInk | 21,352 | 4 | 8 |

Root-relative errors use the wrist as origin. Procrustes alignment is fitted
separately to the joints and mesh vertices. Per-sample outputs include the
sample identifier, view identifiers and reconstruction errors.
