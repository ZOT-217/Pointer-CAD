#!/usr/bin/env bash
# Run manually inside an ACP allocation; rerun the identical command after preemption.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${B4_DDP_PYTHON_BIN:-/root/miniconda/envs/PointerCAD/bin/python}"
OUTPUT_ROOT="${B4_DDP_OUTPUT_ROOT:-/mnt/afs/L202500475/experiment/pointer-v05-b4-ddp-20261020}"
PRESET="${1:?expected single_gpu, ddp2, ddp4, ddp8 or ddp16}"
STAGE="${2:-pilot128-trial}"
[[ $# -le 2 ]] || { echo 'Expected a preset and optional training stage' >&2; exit 1; }

case "${PRESET}" in
  single_gpu) WORLD=1; GLOBAL=8 ;;
  ddp2) WORLD=2; GLOBAL=8 ;;
  ddp4) WORLD=4; GLOBAL=8 ;;
  ddp8) WORLD=8; GLOBAL=8 ;;
  ddp16) WORLD=16; GLOBAL=16 ;;
  *) echo "Unsupported DDP preset: ${PRESET}" >&2; exit 1 ;;
esac
case "${STAGE}" in
  pilot128-trial)
    TRAIN_STAGE=pilot128
    TRAIN_ARGS=(--max-steps 80 --checkpoint-every 40 --eval-every 80)
    ;;
  train512)
    TRAIN_STAGE=train512
    TRAIN_ARGS=(--checkpoint-every 50 --eval-every 200)
    ;;
  train2k)
    TRAIN_STAGE=train2k
    TRAIN_ARGS=(--checkpoint-every 50 --eval-every 800
      --train2k-selection /mnt/afs/L202500475/experiment/pointer-v05-b4-scaleup-20261016/train2k-owner-state-context/train2k-selection.json)
    ;;
  *) echo "Unsupported training stage: ${STAGE}" >&2; exit 1 ;;
esac

if [[ "${PRESET}" == ddp16 ]]; then
  NNODES="${B4_DDP_NNODES:-2}"
  if [[ "${NNODES}" == 1 ]]; then
    NPROC=16
  elif [[ "${NNODES}" == 2 ]]; then
    NPROC=8
    : "${B4_DDP_NODE_RANK:?Set the actual ACP node rank, 0 or 1}"
    : "${B4_DDP_MASTER_ADDR:?Set the actual reachable rendezvous address}"
    : "${B4_DDP_MASTER_PORT:?Set a reachable rendezvous port}"
    [[ "${B4_DDP_NODE_RANK}" == 0 || "${B4_DDP_NODE_RANK}" == 1 ]] || {
      echo 'B4_DDP_NODE_RANK must be 0 or 1' >&2; exit 1;
    }
  else
    echo 'ddp16 supports one node with 16 GPUs or two nodes with 8 GPUs each' >&2
    exit 1
  fi
else
  NNODES=1
  NPROC="${WORLD}"
fi

OUTPUT="${OUTPUT_ROOT}/${STAGE}-${PRESET}-owner-state-context"
export PYTHONPATH="${ROOT}/src:${ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "${OUTPUT}/logs"
LOG_DIR="$(mktemp -d "${OUTPUT}/logs/launch-$(date -u +%Y%m%dT%H%M%SZ)-node${B4_DDP_NODE_RANK:-0}-XXXXXX")"
exec > >(tee "${LOG_DIR}/console.log") 2>&1
printf 'UTC start: %s\nPreset: %s\nStage: %s\nOutput: %s\n' "$(date -u +%FT%TZ)" "${PRESET}" "${STAGE}" "${OUTPUT}"
[[ -x "${PYTHON_BIN}" ]] || { echo "Python executable is unavailable: ${PYTHON_BIN}" >&2; exit 1; }

if [[ "${NNODES}" == 1 ]]; then
  TORCHRUN=(--standalone --nproc_per_node="${NPROC}")
else
  TORCHRUN=(--nnodes=2 --nproc_per_node=8 --node_rank="${B4_DDP_NODE_RANK}"
    --master_addr="${B4_DDP_MASTER_ADDR}" --master_port="${B4_DDP_MASTER_PORT}")
fi
cd "${ROOT}"
exec "${PYTHON_BIN}" -m torch.distributed.run "${TORCHRUN[@]}" \
  --log-dir "${LOG_DIR}/ranks" --redirects 3 --tee 3 \
  scripts/train_pointer_v05_ddp.py --stage "${TRAIN_STAGE}" --output "${OUTPUT}" \
  --epochs 2 --global-actions-per-update "${GLOBAL}" --lr 1e-4 \
  --max-wall-seconds "${B4_DDP_MAX_WALL_SECONDS:-21600}" "${TRAIN_ARGS[@]}"
