#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CONFIG="${CONFIG:-configs/evaluation.yaml}"
CHECKPOINT="${CHECKPOINT:?Set CHECKPOINT to checkpoint.pt or a downloaded GEAR-Hand release directory}"
PROTOCOL="${PROTOCOL:?Set PROTOCOL to dexycb, ho3d, or oakink}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/eval/checkpoint}"
GPU="${GPU:-0}"

# Match the full-test protocol. The evaluator retries smaller batches on CUDA OOM.
case "$PROTOCOL" in
  dexycb) batch_size=4 ;;
  ho3d|oakink) batch_size=8 ;;
  *) echo "Expected PROTOCOL=dexycb, ho3d, or oakink" >&2; exit 2 ;;
esac

CUDA_VISIBLE_DEVICES="$GPU" python -m gear_hand.reconstruction.eval \
  --config "$CONFIG" \
  --checkpoint "$CHECKPOINT" \
  --protocol "$PROTOCOL" \
  --split test --max-samples 0 --amp \
  --batch-size "${BATCH_SIZE:-$batch_size}" --num-workers 0 \
  --output-dir "$OUTPUT_DIR"
