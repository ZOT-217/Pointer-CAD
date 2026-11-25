#!/usr/bin/env bash
# Manual production launch/resume only; no allocation and no automatic smoke.
set -euo pipefail
export B4_V06_MODEL_DIR=/mnt/afs/260010167/cad-mllm-stageone-workspace/zero-balanced-500k/assets/efs/hf-data/models/Qwen2.5-VL-3B-Instruct
ROOT=/mnt/afs/260010167/cad-mllm-stageone-workspace/zero-balanced-500k/assets/efs/Pointer-CAD-bplus-v06-train500k-actions-20261026
EXPERIMENT=/mnt/afs/260010167/cad-mllm-stageone-workspace/zero-balanced-500k/assets/efs/experiments/pointer-v06-bplus-train500k-zero-balanced-20261027
PYTHON_BIN="${B4_V06_PYTHON_BIN:-/root/miniconda/envs/PointerCAD/bin/python}"
[[ -x "${PYTHON_BIN}" ]] || { echo "Python environment missing: ${PYTHON_BIN}" >&2; exit 1; }
export B4_V06_PYTHON_BIN="${PYTHON_BIN}"
export PATH="$(dirname "${PYTHON_BIN}"):${PATH}"
SELECTION="/mnt/afs/260010167/cad-mllm-stageone-workspace/zero-balanced-500k/transfer/derived/selection.json"
OUTPUT="/mnt/afs/260010167/cad-mllm-stageone-workspace/zero-balanced-500k/checkpoints/train500k-actions-ddp4-batch16-owner-state-context"
OUTPUT="${TRAIN500K_OUTPUT:-${OUTPUT}}"
export B4_NATIVE_MAX_STATE_BYTES="${B4_NATIVE_MAX_STATE_BYTES:-335544320}"
NNODES="${TRAIN500K_NNODES:-1}"
[[ $# -eq 0 ]] || { echo 'No arguments expected' >&2; exit 1; }
case "${NNODES}" in 1|2|4) ;; *) echo 'Use one, two or four nodes, four GPUs total' >&2; exit 1;; esac
NPROC=$((4 / NNODES))
NODE_RANK="${TRAIN500K_NODE_RANK:-0}"
if [[ "${NNODES}" == 1 ]]; then
  TORCHRUN=(--standalone --nproc_per_node=4)
else
  : "${TRAIN500K_NODE_RANK:?Set a distinct node rank}"
  : "${TRAIN500K_MASTER_ADDR:?Set the rank-zero host address}"
  : "${TRAIN500K_MASTER_PORT:?Set a reachable rendezvous port}"
  [[ "${NODE_RANK}" =~ ^[0-3]$ && "${NODE_RANK}" -lt "${NNODES}" ]] || exit 1
  TORCHRUN=(--nnodes="${NNODES}" --nproc_per_node="${NPROC}" --node_rank="${NODE_RANK}"
    --master_addr="${TRAIN500K_MASTER_ADDR}" --master_port="${TRAIN500K_MASTER_PORT}")
fi
export PYTHONPATH="${ROOT}/src:${ROOT}:${PYTHONPATH:-}" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
mkdir -p "${OUTPUT}/logs"
LOG_DIR="$(mktemp -d "${OUTPUT}/logs/launch-$(date -u +%Y%m%dT%H%M%SZ)-node${NODE_RANK}-XXXXXX")"
exec > >(tee "${LOG_DIR}/console.log") 2>&1
printf 'UTC %s\nRoot %s\nSelection %s\nOutput %s\n' "$(date -u +%FT%TZ)" "${ROOT}" "${SELECTION}" "${OUTPUT}"
cd "${ROOT}"
"${PYTHON_BIN}" "/mnt/afs/260010167/cad-mllm-stageone-workspace/zero-balanced-500k/transfer/check-selection.py"
exec "${PYTHON_BIN}" -m torch.distributed.run "${TORCHRUN[@]}" \
  --log-dir "${LOG_DIR}/ranks" --redirects 3 --tee 3 \
  scripts/train_pointer_v06_ddp.py --selection "${SELECTION}" --output "${OUTPUT}" \
  --require-full-selection --epochs 2 --global-actions-per-update 16 \
  --checkpoint-every 750 --eval-every 10000 --training-metrics loss --lr 1e-4 \
  --internal-dev-evaluation \
  --batch-actions 2 --batch-max-padded-tokens 2304 --batch-max-native-entities 1024
