#!/usr/bin/env bash
# Manually launch or resume the frozen Train8K run inside a 2-GPU ACP allocation.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
EXPERIMENT=/mnt/afs/L202500475/experiments/pointer-v06-b4-train8k-20261025
export B4_V06_SELECTION="${B4_V06_SELECTION:-${EXPERIMENT}/data/selection.json}"
export B4_V06_OUTPUT_ROOT="${B4_V06_OUTPUT_ROOT:-${EXPERIMENT}/training}"
export B4_V06_RUN_NAME=train8k
export B4_V06_EVAL_EVERY="${B4_V06_EVAL_EVERY:-3000}"
export B4_V06_CHECKPOINT_EVERY="${B4_V06_CHECKPOINT_EVERY:-500}"
export B4_V06_TRAINING_METRICS="${B4_V06_TRAINING_METRICS:-loss}"
[[ $# -eq 0 ]] || { echo 'This experiment accepts no arguments' >&2; exit 1; }
exec bash "${ROOT}/config/pointer_v06_ddp_acp.sh" ddp2
