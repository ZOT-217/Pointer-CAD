#!/usr/bin/env bash
# Manual evaluation on a GPU already allocated by the user.
set -euo pipefail
export B4_V06_MODEL_DIR=/mnt/afs/260010167/cad-mllm-stageone-workspace/zero-balanced-500k/assets/efs/hf-data/models/Qwen2.5-VL-3B-Instruct
ROOT=/mnt/afs/260010167/cad-mllm-stageone-workspace/zero-balanced-500k/assets/efs/Pointer-CAD-bplus-v06-train500k-actions-20261026
EXPERIMENT=/mnt/afs/260010167/cad-mllm-stageone-workspace/zero-balanced-500k/assets/efs/experiments/pointer-v06-bplus-train500k-zero-balanced-20261027
PYTHON_BIN="${B4_V06_PYTHON_BIN:-python3}"
MODE="${1:?Use e1, dev128, dev512, termination, freegen, or final-test}"
STEP="${2:-62502}"
[[ $# -le 2 && "${STEP}" =~ ^[0-9]+$ ]] || exit 1
printf -v STEP8 '%08d' "${STEP}"
CHECKPOINT="/mnt/afs/260010167/cad-mllm-stageone-workspace/zero-balanced-500k/checkpoints/train500k-actions-ddp4-batch16-owner-state-context/step-${STEP8}.pt"
export PYTHONPATH="${ROOT}/src:${ROOT}:${PYTHONPATH:-}" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "/mnt/afs/260010167/cad-mllm-stageone-workspace/zero-balanced-500k/evaluation/logs"
LOG_DIR="$(mktemp -d "/mnt/afs/260010167/cad-mllm-stageone-workspace/zero-balanced-500k/evaluation/logs/${MODE}-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")"
exec > >(tee "${LOG_DIR}/console.log") 2>&1
cd "${ROOT}"
case "${MODE}" in
  e1|dev128|dev512)
    EXTRA=()
    [[ "${MODE}" == e1 ]] || EXTRA=(--split internal_dev --dev-record-limit "${MODE#dev}")
    exec "${PYTHON_BIN}" scripts/evaluate_pointer_v06_fixed_e1.py \
      --selection "/mnt/afs/260010167/cad-mllm-stageone-workspace/zero-balanced-500k/transfer/derived/selection.json" --checkpoint "${CHECKPOINT}" \
      --report "/mnt/afs/260010167/cad-mllm-stageone-workspace/zero-balanced-500k/evaluation/${MODE}-step-${STEP8}.json" "${EXTRA[@]}"
    ;;
  *) echo "Only e1/dev128/dev512 are deployed" >&2; exit 1;;
esac
