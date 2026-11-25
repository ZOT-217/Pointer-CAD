#!/usr/bin/env bash
# Run manually inside a GPU allocation. Rerun the same command to resume.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${B4_V06_PYTHON_BIN:-/root/miniconda/envs/PointerCAD/bin/python}"
SELECTION="${B4_V06_SELECTION:-/mnt/afs/L202500475/experiment/pointer-v06-b4-train2k-20261021/data/selection.json}"
OUTPUT_ROOT="${B4_V06_OUTPUT_ROOT:-/mnt/afs/L202500475/experiment/pointer-v06-b4-train2k-20261021/training}"
RUN_NAME="${B4_V06_RUN_NAME:-train2k}"
EVAL_EVERY="${B4_V06_EVAL_EVERY:-800}"
CHECKPOINT_EVERY="${B4_V06_CHECKPOINT_EVERY:-50}"
TRAINING_METRICS="${B4_V06_TRAINING_METRICS:-full}"
PRESET="${1:?expected single_gpu, ddp2, ddp4, ddp8 or ddp16}"
[[ $# -eq 1 ]] || { echo 'Expected one DDP preset' >&2; exit 1; }

case "${PRESET}" in
  single_gpu) WORLD=1; GLOBAL=8 ;;
  ddp2) WORLD=2; GLOBAL=8 ;;
  ddp4) WORLD=4; GLOBAL=8 ;;
  ddp8) WORLD=8; GLOBAL=8 ;;
  ddp16) WORLD=16; GLOBAL=16 ;;
  *) echo "Unsupported DDP preset: ${PRESET}" >&2; exit 1 ;;
esac
if [[ "${PRESET}" == ddp16 ]]; then
  NNODES="${B4_V06_NNODES:-2}"
  if [[ "${NNODES}" == 1 ]]; then
    NPROC=16
  elif [[ "${NNODES}" == 2 ]]; then
    NPROC=8
    : "${B4_V06_NODE_RANK:?Set node rank 0 or 1}"
    : "${B4_V06_MASTER_ADDR:?Set a reachable rendezvous address}"
    : "${B4_V06_MASTER_PORT:?Set a reachable rendezvous port}"
    [[ "${B4_V06_NODE_RANK}" == 0 || "${B4_V06_NODE_RANK}" == 1 ]] || {
      echo 'B4_V06_NODE_RANK must be 0 or 1' >&2; exit 1;
    }
  else
    echo 'ddp16 supports one 16-GPU node or two 8-GPU nodes' >&2
    exit 1
  fi
else
  NNODES=1
  NPROC="${WORLD}"
fi

OUTPUT="${OUTPUT_ROOT}/${RUN_NAME}-${PRESET}-owner-state-context"
export PYTHONPATH="${ROOT}/src:${ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "${OUTPUT}/logs"
LOG_DIR="$(mktemp -d "${OUTPUT}/logs/launch-$(date -u +%Y%m%dT%H%M%SZ)-node${B4_V06_NODE_RANK:-0}-XXXXXX")"
exec > >(tee "${LOG_DIR}/console.log") 2>&1
printf 'UTC start: %s\nPreset: %s\nSelection: %s\nOutput: %s\n' \
  "$(date -u +%FT%TZ)" "${PRESET}" "${SELECTION}" "${OUTPUT}"
[[ -x "${PYTHON_BIN}" ]] || { echo "Python executable is unavailable: ${PYTHON_BIN}" >&2; exit 1; }
[[ -f "${SELECTION}" ]] || { echo "Canonical v0.6 selection is unavailable: ${SELECTION}" >&2; exit 1; }

if [[ "${NNODES}" == 1 ]]; then
  TORCHRUN=(--standalone --nproc_per_node="${NPROC}")
else
  TORCHRUN=(--nnodes=2 --nproc_per_node=8 --node_rank="${B4_V06_NODE_RANK}"
    --master_addr="${B4_V06_MASTER_ADDR}" --master_port="${B4_V06_MASTER_PORT}")
fi
EXTRA=()
if [[ -n "${B4_V06_MAX_WALL_SECONDS:-}" ]]; then
  EXTRA+=(--max-wall-seconds "${B4_V06_MAX_WALL_SECONDS}")
fi
cd "${ROOT}"
exec "${PYTHON_BIN}" -m torch.distributed.run "${TORCHRUN[@]}" \
  --log-dir "${LOG_DIR}/ranks" --redirects 3 --tee 3 \
  scripts/train_pointer_v06_ddp.py --selection "${SELECTION}" --output "${OUTPUT}" \
  --require-full-selection --epochs 2 --global-actions-per-update "${GLOBAL}" \
  --checkpoint-every "${CHECKPOINT_EVERY}" --eval-every "${EVAL_EVERY}" \
  --training-metrics "${TRAINING_METRICS}" --lr 1e-4 "${EXTRA[@]}"
