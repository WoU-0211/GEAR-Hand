#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

CONFIG=${CONFIG:-configs/geometry_retargeting_virtualcrop.yaml}
GPUS=${GPUS:-0,1,2,3}
MASTER_PORT=${MASTER_PORT:-29511}
NPROC=${NPROC:-$(python -c "print(len('${GPUS}'.split(',')))")}
MAX_VIEWS=${MAX_VIEWS:-}
if [[ -z "${CONDA_PYTHON:-}" ]]; then
  if [[ -n "${CONDA_PREFIX:-}" && -x "$CONDA_PREFIX/bin/python" ]]; then
    CONDA_PYTHON="$CONDA_PREFIX/bin/python"
  else
    CONDA_PYTHON=python
  fi
fi
PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

mkdir -p outputs/logs
STAMP=$(date +%Y%m%d_%H%M%S)
LOG=outputs/logs/geometry_retargeting_${STAMP}.log
PIDFILE=outputs/logs/geometry_retargeting_${STAMP}.pid

CMD=(
  "$CONDA_PYTHON" -m torch.distributed.run
  --nproc_per_node="$NPROC"
  --master_port="$MASTER_PORT"
  -m gear_hand.geometry_retargeting.train
  --config "$CONFIG"
  --index-mode filesystem
)

if [[ -n "$MAX_VIEWS" ]]; then
  CMD+=(--max-views "$MAX_VIEWS")
fi

if [[ -n "${RESUME:-}" ]]; then
  CMD+=(--resume "$RESUME")
fi

CUDA_VISIBLE_DEVICES="$GPUS" PYTORCH_CUDA_ALLOC_CONF="$PYTORCH_CUDA_ALLOC_CONF" nohup "${CMD[@]}" > "$LOG" 2>&1 &
PID=$!
echo "$PID" > "$PIDFILE"

echo "Started GEAR-Hand geometry retargeting"
echo "  pid: $PID"
echo "  log: $PROJECT_DIR/$LOG"
echo "  pidfile: $PROJECT_DIR/$PIDFILE"
echo "  max_views override: ${MAX_VIEWS:-<config per-dataset>}"
echo "  tail: tail -f $PROJECT_DIR/$LOG"
