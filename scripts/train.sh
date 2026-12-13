#!/usr/bin/env bash
# Run from a fresh output directory. Each torchrun must finish before the next.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

python="${PYTHON:-python}"
run="${RUN_DIR:-outputs/pipeline}"
dry=0
if [[ $# == 1 && $1 == --dry-run ]]; then
    dry=1
elif [[ $# != 0 ]]; then
    echo "Usage: bash scripts/train.sh [--dry-run]" >&2
    exit 2
fi

# Resolve inherited YAML once. Keep the original single-stage configs intact.
"$python" - "$run" "$dry" <<'PY'
import sys
from pathlib import Path
import yaml
from gear_hand.config import load_config

run = Path(sys.argv[1])
dry = bool(int(sys.argv[2]))
names = ("geometry_retargeting_virtualcrop", "coarse_stage_a", "coarse_stage_b", "refiner")
configs = [load_config(f"configs/{name}.yaml") for name in names]
geometry, stage_a, stage_b, refiner = configs
stage_a["model"]["lora_checkpoint"] = str(run / names[0] / "checkpoints/lora.pt")
if not dry:
    from gear_hand.geometry_retargeting.data import build_sample_index

    for file in (geometry["project"]["official_checkpoint_path"],
                 stage_a["model"]["official_checkpoint_path"],
                 Path(stage_a["mano"]["assets_root"]) / "models/MANO_RIGHT.pkl"):
        if not Path(file).is_file():
            raise SystemExit(f"Missing asset: {file}. See docs/data.md.")
    for key, pattern in (("dexycb_mv", "DexYCB_mv_train-*.tar"),
                         ("ho3d_mv", "HO3D_mv_train-*.tar"),
                         ("oakink_mv", "Oakink_mv_train+val-*.tar")):
        root = Path(stage_b["data"]["roots"][key])
        if not any(root.glob(pattern)):
            raise SystemExit(f"No training shards matching {root / pattern}")
    run.mkdir(parents=True, exist_ok=False)

for name, cfg in zip(names, configs):
    cfg["project"]["output_root"] = str(run / name)
    cfg["logging"]["tensorboard_dir"] = str(run / name / "tensorboard")
    print(f"{name}: {cfg['training']['max_steps']} steps -> {run / name}")
    if not dry:
        (run / f"{name}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

if not dry:
    # Build the shared cache before distributed workers try to write it.
    index = build_sample_index(geometry)
    for name, ratio in geometry["datasets"]["mix_ratio"].items():
        if ratio > 0 and not index.get(name):
            raise SystemExit(f"No geometry samples indexed for {name}. Check the RGB-D paths.")
PY

launch() {
    local stage=$1 devices=$2 module=$3 artifact=$4
    shift 4
    local -a ids
    IFS=, read -r -a ids <<< "$devices"
    local -a cmd=("$python" -m torch.distributed.run --standalone
        --nproc_per_node="${#ids[@]}" -m "gear_hand.$module.train"
        --config "$run/$stage.yaml" "$@")
    printf 'CUDA_VISIBLE_DEVICES=%s ' "$devices"
    printf '%q ' "${cmd[@]}"
    printf '\n'
    if [[ "$dry" == 1 ]]; then return; fi
    CUDA_VISIBLE_DEVICES="$devices" "${cmd[@]}" 2>&1 | tee "$run/$stage.log"
    if [[ ! -s "$run/$stage/checkpoints/$artifact" ]]; then
        echo "Missing $stage output: $artifact" >&2
        exit 1
    fi
}

launch geometry_retargeting_virtualcrop "${GPUS:-0,1,2,3}" geometry_retargeting lora.pt
launch coarse_stage_a "${GPUS:-0,1,2,3}" reconstruction checkpoint.pt
launch coarse_stage_b "${GPUS:-0,1}" reconstruction checkpoint.pt \
    --warm-start "$run/coarse_stage_a/checkpoints/checkpoint.pt"
launch refiner "${GPUS:-0}" reconstruction checkpoint.pt \
    --warm-start "$run/coarse_stage_b/checkpoints/checkpoint.pt"
