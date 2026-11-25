#!/usr/bin/env bash
# One manually launched GPU process; the same command resumes after preemption.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN=/root/miniconda/envs/PointerCAD/bin/python
CONFIG="${ROOT}/config/pointer_v05_scaleup/train2k_owner_scale.json"
OUTPUT=/mnt/afs/L202500475/experiment/pointer-v05-b4-scaleup-20261016/train2k-owner-state-context
SELECTION="${OUTPUT}/train2k-selection.json"
export PYTHONPATH="${ROOT}/src:${ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "${OUTPUT}/logs"
LOG_DIR="$(mktemp -d "${OUTPUT}/logs/launch-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")"
exec > >(tee "${LOG_DIR}/console.log") 2>&1
printf 'UTC start: %s\nExperiment: train2k-owner-state-context\nOutput: %s\n' "$(date -u +%FT%TZ)" "${OUTPUT}"
[[ $# -eq 0 ]] || { echo 'This experiment accepts no arguments' >&2; exit 1; }

cd "${ROOT}"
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

if (( LATEST_STEP < 0 )) && [[ -e "${OUTPUT}/metrics.jsonl" ]]; then
  echo 'Metrics exist without a complete checkpoint; preserve this run for inspection' >&2
  exit 1
fi
if [[ ! -s "${SELECTION}" ]] && (( LATEST_STEP >= 0 )); then
  echo 'A checkpoint exists without its frozen Train2K selection manifest' >&2
  exit 1
fi
"${PYTHON_BIN}" -u -m scripts.pointer_v05_train2k_data \
  --config "${CONFIG}" --selection "${SELECTION}"

SETTINGS="$("${PYTHON_BIN}" - "${CONFIG}" "${SELECTION}" "${OUTPUT}" <<'PY'
import json
import math
import sys

config = json.load(open(sys.argv[1], encoding="utf-8"))
selection = json.load(open(sys.argv[2], encoding="utf-8"))
assert config["output"] == sys.argv[3]
assert config["stage"] == "train2k" and config["owner_state_context"] is True
assert selection["distinct_train_records"] == config["selection"]["distinct_train_records"] == 2048
assert selection["epochs"] == config["epochs"] == 2
assert selection["accumulation"] == config["accumulation"] == 8
max_steps = selection["optimizer_updates_total"]
assert max_steps == config["epochs"] * math.ceil(selection["actions_per_epoch"] / config["accumulation"])
intervals = config["evaluation_target_intervals"]
eval_every = max(200, math.ceil(max_steps / intervals / 100) * 100)
eval_steps = []
compute_match = config["compute_matched_eval_step"]
if compute_match < max_steps:
    eval_steps.append(compute_match)
print(max_steps)
for name, value in (("stage", config["stage"]), ("epochs", config["epochs"]),
                    ("max-steps", max_steps), ("accumulation", config["accumulation"]),
                    ("checkpoint-every", config["checkpoint_every"]),
                    ("eval-every", eval_every), ("lr", config["lr"])):
    print("--" + name)
    print(value)
print("--eval-steps")
for value in eval_steps:
    print(value)
print("--owner-state-context")
print("--train2k-selection")
print(sys.argv[2])
PY
)"
mapfile -t VALUES <<< "${SETTINGS}"
MAX_STEPS="${VALUES[0]}"
TRAINER_ARGS=("${VALUES[@]:1}")

if (( LATEST_STEP > MAX_STEPS )); then
  echo "Checkpoint step ${LATEST_STEP} exceeds the ${MAX_STEPS}-update budget" >&2
  exit 1
fi
if "${PYTHON_BIN}" - "${OUTPUT}" "${MAX_STEPS}" <<'PY'
import json
import sys
from pathlib import Path

output, max_steps = Path(sys.argv[1]), int(sys.argv[2])
metrics = output / "metrics.jsonl"
if not metrics.is_file():
    raise SystemExit(1)
complete = False
for line in metrics.read_text(encoding="utf-8").splitlines():
    row = json.loads(line)
    if row.get("phase") == "complete" and row.get("global_step") == max_steps:
        complete = True
report = output / f"fixed-eval-step-{max_steps:08d}.json"
if not complete or not report.is_file() or json.loads(report.read_text()).get("global_step") != max_steps:
    raise SystemExit(1)
print(f"Train2K already complete at step {max_steps}; final fixed E1 is present")
PY
then
  exit 0
fi

EXTRA=()
if (( LATEST_STEP >= 0 )); then
  echo "Restoring latest complete checkpoint: ${LATEST_CHECKPOINT}"
  EXTRA+=(--resume "${LATEST_CHECKPOINT}")
else
  echo 'Starting fresh from the original Qwen/LoRA/UV-Net initialization'
fi
"${PYTHON_BIN}" -c 'import torch; assert torch.cuda.is_available(), "CUDA is required inside the GPU allocation"'
exec "${PYTHON_BIN}" -u scripts/train_pointer_v05_scaleup.py \
  --mode train --output "${OUTPUT}" "${TRAINER_ARGS[@]}" \
  --max-wall-seconds "${B4_MAX_WALL_SECONDS:-86400}" "${EXTRA[@]}"
