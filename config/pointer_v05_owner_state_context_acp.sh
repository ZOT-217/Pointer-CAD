#!/usr/bin/env bash
# Run once in a GPU allocation; reuse this command after interruption.
set -euo pipefail
[[ $# -eq 0 ]] || { echo 'The owner-state experiment accepts no arguments' >&2; exit 1; }
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN=/root/miniconda/envs/PointerCAD/bin/python
OUTPUT=/mnt/afs/L202500475/experiment/pointer-v05-b4-scaleup-20261016/pilot128-owner-state-context
export PYTHONPATH="${ROOT}/src:${ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "${OUTPUT}/logs"
LOG_DIR="$(mktemp -d "${OUTPUT}/logs/launch-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")"
exec > >(tee "${LOG_DIR}/console.log") 2>&1
printf 'UTC start: %s\nExperiment: pilot128-owner-state-context\nOutput: %s\n' "$(date -u +%FT%TZ)" "${OUTPUT}"

LATEST_STEP=-1
LATEST_CHECKPOINT=
for CANDIDATE in "${OUTPUT}"/step-*.pt; do
  [[ -f "${CANDIDATE}" && -s "${CANDIDATE}" && ! -L "${CANDIDATE}" ]] || continue
  NAME="${CANDIDATE##*/}"
  [[ "${NAME}" =~ ^step-([0-9]{8})\.pt$ ]] || continue
  CANDIDATE_STEP=$((10#${BASH_REMATCH[1]}))
  if (( CANDIDATE_STEP > LATEST_STEP )); then
    LATEST_STEP=${CANDIDATE_STEP}
    LATEST_CHECKPOINT=${CANDIDATE}
  fi
done
if (( LATEST_STEP > 622 )); then
  echo "Checkpoint step ${LATEST_STEP} exceeds the 622-update budget" >&2
  exit 1
fi
EXTRA=()
if [[ -n "${LATEST_CHECKPOINT}" ]]; then
  echo "Restoring latest complete checkpoint: ${LATEST_CHECKPOINT}"
  EXTRA+=(--resume "${LATEST_CHECKPOINT}")
elif [[ -e "${OUTPUT}/metrics.jsonl" ]]; then
  echo 'Metrics exist without a complete checkpoint; preserve this run for inspection' >&2
  exit 1
else
  echo 'Starting fresh from the Pilot128 initialization policy'
fi

"${PYTHON_BIN}" -c 'import torch; assert torch.cuda.is_available(), "CUDA is required inside the GPU allocation"'
cd "${ROOT}"
exec "${PYTHON_BIN}" -u scripts/train_pointer_v05_scaleup.py \
  --stage pilot128 --mode train --owner-state-context --output "${OUTPUT}" \
  --epochs 2 --max-steps 622 --accumulation 8 --checkpoint-every 25 \
  --eval-every 100 --lr 1e-4 --max-wall-seconds "${B4_MAX_WALL_SECONDS:-21600}" \
  "${EXTRA[@]}"
