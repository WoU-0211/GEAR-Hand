# Data and Weights

Download the [POEM-v2 datasets](https://huggingface.co/datasets/JubSteven/POEM-v2):

```bash
hf download JubSteven/POEM-v2 --repo-type dataset \
  --include "DexYCB_mv/*" "HO3D_mv/*" "HO3D_mv_test/*" "Oakink_mv/*" \
  --local-dir data/POEM-v2/dataset_tars
```

Place the [MANO v1.2](https://mano.is.tue.mpg.de/) files in `assets/mano_v1_2/models/`:

```text
MANO_RIGHT.pkl
MANO_LEFT.pkl
```

## Training only

- [VGGT-1B](https://huggingface.co/facebook/VGGT-1B): `checkpoints/vggt.pt`
- [DexYCB](https://dex-ycb.github.io/) RGB-D and calibration: `data/raw/DexYCB/extracted/`
- [HO3D v3](https://github.com/shreyashampali/ho3d) RGB-D and calibration: `data/raw/HO3D_v3/{train,calibration}/`
