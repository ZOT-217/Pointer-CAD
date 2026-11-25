#!/usr/bin/env bash
# Run inside one allocated GPU shell; the same command resumes after preemption.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN=/root/miniconda/envs/PointerCAD/bin/python
OUTPUT=/mnt/afs/L202500475/experiment/pointer-v05-b4-scaleup-20261016/train512-owner-state-context
export PYTHONPATH="${ROOT}/src:${ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "${OUTPUT}/logs"
LOG_DIR="$(mktemp -d "${OUTPUT}/logs/launch-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")"
exec > >(tee "${LOG_DIR}/console.log") 2>&1
printf 'UTC start: %s\nExperiment: train512-owner-state-context\nOutput: %s\n' "$(date -u +%FT%TZ)" "${OUTPUT}"
[[ $# -eq 0 ]] || { echo 'This experiment accepts no arguments' >&2; exit 1; }

SETTINGS="$("${PYTHON_BIN}" - "${ROOT}/config/pointer_v05_scaleup/train512_owner_scale.json" "${OUTPUT}" <<'PY'
import json
import sys

config = json.load(open(sys.argv[1]))
assert config['output'] == sys.argv[2]
assert config['stage'] == 'train512' and config['owner_state_context'] is True
print(config['max_steps'])
for name in ('stage', 'epochs', 'max_steps', 'accumulation', 'checkpoint_every', 'eval_every', 'lr'):
    print('--' + name.replace('_', '-'))
    print(config[name])
print('--owner-state-context')
print('--eval-steps')
for step in config['eval_steps']:
    print(step)
PY
)"
mapfile -t VALUES <<< "${SETTINGS}"
MAX_STEPS="${VALUES[0]}"
TRAINER_ARGS=("${VALUES[@]:1}")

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
if (( LATEST_STEP > MAX_STEPS )); then
  echo "Checkpoint step ${LATEST_STEP} exceeds the ${MAX_STEPS}-update budget" >&2
  exit 1
fi
EXTRA=()
if [[ -n "${LATEST_CHECKPOINT}" ]]; then
  echo "Restoring latest complete checkpoint: ${LATEST_CHECKPOINT}"
  # Include the final checkpoint: the trainer completes/reuses final E1 and exits.
  EXTRA+=(--resume "${LATEST_CHECKPOINT}")
elif [[ -e "${OUTPUT}/metrics.jsonl" ]]; then
  echo 'Metrics exist without a complete checkpoint; preserve this run for inspection' >&2
  exit 1
else
  echo 'Starting fresh from the Owner128 initialization policy'
fi

"${PYTHON_BIN}" -c 'import torch; assert torch.cuda.is_available(), "CUDA is required inside the GPU allocation"'
cd "${ROOT}"
exec "${PYTHON_BIN}" -u scripts/train_pointer_v05_scaleup.py \
  --mode train --output "${OUTPUT}" "${TRAINER_ARGS[@]}" \
  --max-wall-seconds "${B4_MAX_WALL_SECONDS:-21600}" "${EXTRA[@]}"
