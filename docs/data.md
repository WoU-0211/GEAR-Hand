# Data and Preprocessing

## Sources and Licenses

Use the [official POEM-v2 repository](https://github.com/JubSteven/POEM-v2)
and its [WebDataset release](https://huggingface.co/datasets/JubSteven/POEM-v2).
Observe the original DexYCB, HO3D, OakInk, and MANO licenses and any required
registrations. We redistribute neither images nor annotation archives.

After obtaining access, download the needed shards:

```bash
hf download JubSteven/POEM-v2 --repo-type dataset \
  --include "DexYCB_mv/*" "HO3D_mv/*" "HO3D_mv_test/*" "Oakink_mv/*" \
  --local-dir data/POEM-v2/dataset_tars
```

Keep the original shard and sample names. Directory capitalization matters:
`Oakink_mv`, not `OakInk_mv`. Train/eval use their corresponding shard
patterns; a missing test split is an error, never a train-split substitute.
Update `data.roots` in the reconstruction/evaluation configs to these folders.
User-local absolute paths are allowed; no author-specific paths are required.

## Geometry-First Retargeting Inputs

RGB WebDataset shards alone are **not sufficient** for camera/depth/point
retargeting. Also prepare the original registered RGB-D/calibration data from
[DexYCB](https://dex-ycb.github.io/) and
[HO3D](https://github.com/shreyashampali/ho3d). Set `paths.dexycb_root`,
`paths.ho3d_root`, and `paths.poem_v2_tars` in
`configs/geometry_retargeting_virtualcrop.yaml`.

The indexing and depth readers are in `gear_hand/geometry_retargeting/data.py`
and `adapters.py`. DexYCB reads aligned depth, calibrated intrinsics and
extrinsics. HO3D reads its encoded depth, camMat, camera ordering, and
multi-camera transforms. `virtual_adapters.py` uses the same virtual camera
for RGB and supervision. The legacy affine helpers are retained only because
the virtual adapters reuse their dataset readers; the supplied training
configuration selects centered virtual-camera crop.

`virtual_camera_crop.py` implements a rotated virtual camera with principal
point [259,259] for 518x518 inputs, and depth inverse warping.
`geometry.py` unprojects valid crop depth and transforms point maps into the
first input view. The pipeline creates these targets online rather than
caching a dense point cloud for every sample.

## Coarse-to-Fine Inputs

`gear_hand/reconstruction/data_wds.py` reads multiview WDS labels, samples and
orders views, applies the virtual crop, and transforms supervision into the
first selected view. `virtual_crop.py` defines the virtual-camera transform.
Do not replace it with an affine bounding-box crop while keeping a camera head
whose principal point is centered.

The adapter distinguishes camera-to-world DexYCB/HO3D extrinsics from
world-to-camera OakInk extrinsics. Training randomizes view selection/order;
evaluation preserves deterministic source ordering and uses 8/5/4 views.
The first view is a coordinate anchor, not necessarily a fixed physical camera
across training samples.

Both prediction and geometry GT use vertices -> MANO joint regressor +
fingertip vertices -> 21 OpenPose-order joints. The order is wrist, thumb,
index, middle, ring, pinky; each finger contributes base/middle/distal/tip.
The 16 MANO rotation order is different and is not reordered by this 21-joint
mapping. Geometry losses use the mesh-derived joints, not raw dataset joints.
2D geometry targets are these GT joints projected with GT crop cameras.
Label visibility controls valid 2D supervision; predicted cameras are the
model's projection inputs, never replaced by GT cameras at inference.

For interpretation and inference compatibility of MANO mean pose, see
[training notes](training.md#mano-compatibility). Do not infer a checkpoint's
actual mean buffer solely from an archived YAML boolean.

## Asset Placement

Download VGGT from [facebook/VGGT-1B](https://huggingface.co/facebook/VGGT-1B)
and set the base checkpoint path. Do not substitute a different VGGT variant
without revalidating the learned LoRA. Obtain MANO v1.2 through the
[official MANO website](https://mano.is.tue.mpg.de/) and extract it as:

```text
assets/mano_v1_2/models/MANO_RIGHT.pkl
assets/mano_v1_2/models/MANO_LEFT.pkl
checkpoints/vggt.pt
```

For inference from the complete released model, a separate `vggt.pt` is not
needed; it is needed for new geometry-retargeting training.
The [manotorch installation instructions](https://github.com/lixiny/manotorch)
describe the licensed MANO directory layout. Model files and raw data are
excluded from Git. MANO assets and raw data are excluded from the model release;
the full model includes VGGT tensors under the accompanying VGGT License.
