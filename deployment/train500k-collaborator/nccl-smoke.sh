#!/usr/bin/env bash
# Manual only. Use the SAME four-H100 allocation immediately before production.
set -euo pipefail
export B4_V06_MODEL_DIR=/mnt/afs/260010167/cad-mllm-stageone-workspace/zero-balanced-500k/assets/efs/hf-data/models/Qwen2.5-VL-3B-Instruct
ROOT=/mnt/afs/260010167/cad-mllm-stageone-workspace/zero-balanced-500k/assets/efs/Pointer-CAD-bplus-v06-train500k-actions-20261026
EXPERIMENT=/mnt/afs/260010167/cad-mllm-stageone-workspace/zero-balanced-500k/assets/efs/experiments/pointer-v06-bplus-train500k-zero-balanced-20261027
PYTHON_BIN="${B4_V06_PYTHON_BIN:-/root/miniconda/envs/PointerCAD/bin/python}"
[[ -x "${PYTHON_BIN}" ]] || { echo "Python environment missing: ${PYTHON_BIN}" >&2; exit 1; }
export B4_V06_PYTHON_BIN="${PYTHON_BIN}"
export PATH="$(dirname "${PYTHON_BIN}"):${PATH}"
export PYTHONPATH="${ROOT}/src:${ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
[[ $# -eq 0 ]] || { echo 'No arguments expected' >&2; exit 1; }
NNODES="${TRAIN500K_NNODES:-1}"
mkdir -p /mnt/afs/260010167/cad-mllm-stageone-workspace/zero-balanced-500k/logs/smoke
if [[ "${NNODES}" == 1 ]]; then
  RUN="$(mktemp -d "/mnt/afs/260010167/cad-mllm-stageone-workspace/zero-balanced-500k/logs/smoke/invocation-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")"
  NODE_RANK=0
  TORCHRUN=(--standalone --nproc_per_node=4)
else
  [[ "${NNODES}" == 2 || "${NNODES}" == 4 ]] || exit 1
  : "${TRAIN500K_NODE_RANK:?Set a distinct node rank}"
  : "${TRAIN500K_MASTER_ADDR:?Set the rank-zero host}"
  : "${TRAIN500K_MASTER_PORT:?Set a reachable rendezvous port}"
  : "${TRAIN500K_SMOKE_RUN:?Set one fresh shared AFS invocation path on all nodes}"
  NODE_RANK="${TRAIN500K_NODE_RANK}"
  [[ "${NODE_RANK}" =~ ^[0-3]$ && "${NODE_RANK}" -lt "${NNODES}" ]] || exit 1
  RUN="${TRAIN500K_SMOKE_RUN}"
  TORCHRUN=(--nnodes="${NNODES}" --nproc_per_node="$((4 / NNODES))" --node_rank="${NODE_RANK}"
    --master_addr="${TRAIN500K_MASTER_ADDR}" --master_port="${TRAIN500K_MASTER_PORT}")
fi
LOG_DIR="${RUN}/logs/node${NODE_RANK}"
mkdir -p "${LOG_DIR}"
exec > >(tee "${LOG_DIR}/console.log") 2>&1
printf 'Manual real Qwen + NCCL smoke; UTC %s\n' "$(date -u +%FT%TZ)"
cd "${ROOT}"
# One initialization; normal warmup, normal measurement, forced-guard measurement.
# Each pass has global blocks 16 + 3. Partial rank counts are 0,1,1,1.
exec timeout --signal=TERM --kill-after=60s 1800s \
  "${PYTHON_BIN}" -m torch.distributed.run "${TORCHRUN[@]}" \
  --log-dir "${LOG_DIR}/ranks" --redirects 3 --tee 3 \
  scripts/benchmark_pointer_v06_batch2_ddp.py \
  --selection "/mnt/afs/260010167/cad-mllm-stageone-workspace/zero-balanced-500k/transfer/derived/nccl-smoke-selection.json" \
  --workload "${EXPERIMENT}/data/nccl-smoke-workload.json" \
  --output "${RUN}/results" --four-gpu-smoke \
  --global-actions-per-update 16 --batch-actions 2 \
  --batch-max-padded-tokens 2304 --batch-max-native-entities 1024 \
  --warmup 1 --iterations 2
