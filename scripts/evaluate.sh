#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CONFIG="${CONFIG:-configs/evaluation.yaml}"
CHECKPOINT="${CHECKPOINT:?Set CHECKPOINT to checkpoint.pt or a downloaded GEAR-Hand release directory}"
PROTOCOL="${PROTOCOL:?Set PROTOCOL to dexycb, ho3d, or oakink}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/eval/checkpoint}"
GPU="${GPU:-0}"

CUDA_VISIBLE_DEVICES="$GPU" python -m gear_hand.reconstruction.eval \
  --config "$CONFIG" \
  --checkpoint "$CHECKPOINT" \
  --protocol "$PROTOCOL" \
  --output-dir "$OUTPUT_DIR"
