#!/usr/bin/env bash
# Manual four-GPU resume; checkpoint migration must already have succeeded.
set -euo pipefail
WORKSPACE=/mnt/afs/260010167/cad-mllm-stageone-workspace/zero-balanced-500k
export TRAIN500K_OUTPUT="${WORKSPACE}/checkpoints/train500k-actions-ddp4-batch16-native320m"
export B4_NATIVE_MAX_STATE_BYTES=335544320
[[ -s "${TRAIN500K_OUTPUT}/checkpoint-migration.json" ]] || { echo 'Missing checkpoint migration receipt' >&2; exit 1; }
exec bash "${WORKSPACE}/transfer/train.sh"
