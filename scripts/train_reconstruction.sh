#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
CONFIG="${CONFIG:-configs/coarse_stage_a.yaml}"
GPUS="${GPUS:-0,1,2,3}"
MASTER_PORT="${MASTER_PORT:-29531}"
RESUME="${RESUME:-}"
WARM_START="${WARM_START:-}"
PYTHON="${PYTHON:-python}"
"$PYTHON" - "$CONFIG" "$RESUME" "$WARM_START" <<'PY'
import sys
from gear_hand.config import load_config, validate_stage_initialization
validate_stage_initialization(load_config(sys.argv[1]), resume=sys.argv[2], warm_start=sys.argv[3])
PY
NPROC=$("$PYTHON" - <<PY
print(len("$GPUS".split(',')))
PY
)
mkdir -p outputs/logs
TS=$(date +%Y%m%d_%H%M%S)
LOG="outputs/logs/reconstruction_${TS}.log"
PIDFILE="outputs/logs/reconstruction_${TS}.pid"
export CUDA_VISIBLE_DEVICES="$GPUS"
CMD=("$PYTHON" -m torch.distributed.run --nproc_per_node="$NPROC" --master_port="$MASTER_PORT" -m gear_hand.reconstruction.train --config "$CONFIG")
if [[ -n "$RESUME" ]]; then
  CMD+=(--resume "$RESUME")
fi
if [[ -n "$WARM_START" ]]; then
  CMD+=(--warm-start "$WARM_START")
fi
nohup "${CMD[@]}" > "$LOG" 2>&1 &
echo $! > "$PIDFILE"
echo "[launch] root=$ROOT"
echo "[launch] config=$CONFIG"
echo "[launch] gpus=$GPUS nproc=$NPROC master_port=$MASTER_PORT"
if [[ -n "$RESUME" ]]; then
  echo "[launch] resume=$RESUME"
fi
if [[ -n "$WARM_START" ]]; then
  echo "[launch] warm_start=$WARM_START"
fi
echo "[launch] log=$ROOT/$LOG"
echo "[launch] pid=$(cat "$PIDFILE")"
echo "[launch] tail -f $ROOT/$LOG"
echo "[launch] tensorboard --logdir $ROOT/outputs --port 6006"
