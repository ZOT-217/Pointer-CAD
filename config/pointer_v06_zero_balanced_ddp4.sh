#!/usr/bin/env bash
# Manual production launch/resume only; no allocation and no automatic smoke.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
EXPERIMENT=/mnt/afs/L202500475/experiment/pointer-v06-bplus-train500k-zero-balanced-20261027
PYTHON_BIN="${B4_V06_PYTHON_BIN:-/root/miniconda/envs/PointerCAD/bin/python}"
SELECTION="${EXPERIMENT}/data/selection.json"
OUTPUT="${EXPERIMENT}/training/train500k-actions-ddp4-batch16-owner-state-context"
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
"${PYTHON_BIN}" -m scripts.check_pointer_v06_zero_balanced --launch-only
exec "${PYTHON_BIN}" -m torch.distributed.run "${TORCHRUN[@]}" \
  --log-dir "${LOG_DIR}/ranks" --redirects 3 --tee 3 \
  scripts/train_pointer_v06_ddp.py --selection "${SELECTION}" --output "${OUTPUT}" \
  --require-full-selection --epochs 2 --global-actions-per-update 16 \
  --checkpoint-every 750 --eval-every 10000 --training-metrics loss --lr 1e-4 \
  --internal-dev-evaluation \
  --batch-actions 2 --batch-max-padded-tokens 2304 --batch-max-native-entities 1024
