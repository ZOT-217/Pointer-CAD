#!/usr/bin/env bash
# Manually invoke one stage inside an ACP shell. No scheduler integration.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="${1:?use preflight, microfit, pilot128, pilot128-continue, train512, evaluate or resume}"
shift
PYTHON_BIN=/root/miniconda/envs/PointerCAD/bin/python
OUTPUT_ROOT=/mnt/afs/L202500475/experiment/pointer-v05-b4-scaleup-20261016
export PYTHONPATH="${ROOT}/src:${ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
MAX_WALL_SECONDS="${B4_MAX_WALL_SECONDS:-21600}"

if [[ "${MODE}" == preflight ]]; then
  exec "${PYTHON_BIN}" "${ROOT}/scripts/check_pointer_v05_scaleup.py"
fi

case "${MODE}" in
  microfit)
    STAGE=microfit; RUN_MODE=train; EPOCHS=40; MAX_STEPS=320; ACCUM=1; CHECKPOINT_EVERY=20; EVAL_EVERY=20
    ;;
  pilot128)
    STAGE=pilot128; RUN_MODE=train; EPOCHS=2; MAX_STEPS=622; ACCUM=8; CHECKPOINT_EVERY=25; EVAL_EVERY=100
    ;;
  pilot128-continue)
    STAGE=pilot128; RUN_MODE=train; EPOCHS=3; MAX_STEPS=933; ACCUM=8; CHECKPOINT_EVERY=25; EVAL_EVERY=100
    ;;
  train512)
    STAGE=train512; RUN_MODE=train; EPOCHS=2; MAX_STEPS=2628; ACCUM=8; CHECKPOINT_EVERY=50; EVAL_EVERY=200
    ;;
  evaluate|resume)
    STAGE="${B4_STAGE:?Set B4_STAGE to microfit, pilot128 or train512}"
    [[ "${STAGE}" == microfit || "${STAGE}" == pilot128 || "${STAGE}" == train512 ]] || exit 1
    case "${STAGE}" in
      microfit) EPOCHS=40; MAX_STEPS=320; ACCUM=1; CHECKPOINT_EVERY=20; EVAL_EVERY=20 ;;
      pilot128) EPOCHS=2; MAX_STEPS=622; ACCUM=8; CHECKPOINT_EVERY=25; EVAL_EVERY=100 ;;
      train512) EPOCHS=2; MAX_STEPS=2628; ACCUM=8; CHECKPOINT_EVERY=50; EVAL_EVERY=200 ;;
    esac
    if [[ "${MODE}" == evaluate ]]; then RUN_MODE=evaluate; else RUN_MODE=train; fi
    : "${B4_CHECKPOINT:?Set B4_CHECKPOINT to the checkpoint path for this stage}"
    ;;
  *) echo "Unknown mode: ${MODE}" >&2; exit 1 ;;
esac

OUTPUT="${OUTPUT_ROOT}/${STAGE}"
if [[ "${MODE}" == pilot128-continue ]]; then OUTPUT="${OUTPUT_ROOT}/pilot128-continuation-lr2p5e-5"; fi
if [[ "${MODE}" == evaluate ]]; then OUTPUT="${OUTPUT}/evaluation"; fi
mkdir -p "${OUTPUT}/logs"
LOG_DIR="$(mktemp -d "${OUTPUT}/logs/launch-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")"
exec > >(tee "${LOG_DIR}/console.log") 2>&1
printf 'UTC start: %s\nMode: %s\nStage: %s\nOutput: %s\n' "$(date -u +%FT%TZ)" "${MODE}" "${STAGE}" "${OUTPUT}"
EXTRA=()
if [[ "${MODE}" == pilot128-continue ]]; then
  [[ $# -eq 0 ]] || { echo 'The bounded continuation accepts no extra trainer arguments' >&2; exit 1; }
  EXTRA+=(--continuation-config "${ROOT}/config/pointer_v05_scaleup/pilot128_continuation.json" --lr 2.5e-5)
fi
if [[ "${MODE}" == microfit || "${MODE}" == pilot128 || "${MODE}" == pilot128-continue || "${MODE}" == train512 ]]; then
  # The trainer publishes .pt only after an atomic rename from .tmp.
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
    echo "Checkpoint step ${LATEST_STEP} exceeds the ${STAGE} budget ${MAX_STEPS}" >&2
    exit 1
  fi
  if (( LATEST_STEP == MAX_STEPS )) && [[ "${MODE}" != pilot128-continue ]]; then
    echo "Stage ${STAGE} complete at ${LATEST_CHECKPOINT}"
    exit 0
  fi
  if [[ -n "${LATEST_CHECKPOINT}" ]]; then
    echo "Resuming from latest complete checkpoint: ${LATEST_CHECKPOINT}"
    EXTRA+=(--resume "${LATEST_CHECKPOINT}")
  elif [[ -e "${OUTPUT}/metrics.jsonl" ]]; then
    echo "Training metrics exist but there is no complete checkpoint in ${OUTPUT}; preserve the run for manual recovery" >&2
    exit 1
  else
    if [[ "${MODE}" == pilot128-continue ]]; then
      echo 'Continuing the pinned step-622 model and optimizer; constant LR 2.5e-5, stop at 933'
    else
      echo "Starting fresh stage ${STAGE}"
    fi
  fi
fi
"${PYTHON_BIN}" -c 'import torch; assert torch.cuda.is_available(), "CUDA is required inside the ACP allocation"'
[[ -f "${ROOT}/config/pointer_v05_scaleup/index.json" && -f "${ROOT}/config/pointer_v05_scaleup/microfit.json" ]] || {
  echo 'Certified B3 index or microfit manifest is missing' >&2; exit 1;
}
if [[ "${RUN_MODE}" == train && "${MODE}" != resume && ${#EXTRA[@]} -eq 0 && -e "${OUTPUT}/metrics.jsonl" ]]; then
  echo "Stage output already has training metrics: ${OUTPUT}; use resume" >&2
  exit 1
fi
if [[ "${MODE}" == resume ]]; then
  [[ -f "${B4_CHECKPOINT}" && "$(realpath "$(dirname "${B4_CHECKPOINT}")")" == "$(realpath -m "${OUTPUT}")" ]] || {
    echo "Resume checkpoint must exist in ${OUTPUT}" >&2; exit 1;
  }
fi
if [[ "${MODE}" == resume ]]; then EXTRA+=(--resume "${B4_CHECKPOINT}"); fi
if [[ "${MODE}" == evaluate ]]; then EXTRA+=(--checkpoint "${B4_CHECKPOINT}"); fi
cd "${ROOT}"
exec "${PYTHON_BIN}" -u scripts/train_pointer_v05_scaleup.py \
  --stage "${STAGE}" --mode "${RUN_MODE}" --output "${OUTPUT}" \
  --epochs "${EPOCHS}" --max-steps "${MAX_STEPS}" --accumulation "${ACCUM}" \
  --checkpoint-every "${CHECKPOINT_EVERY}" --eval-every "${EVAL_EVERY}" \
  --max-wall-seconds "${MAX_WALL_SECONDS}" "${EXTRA[@]}" "$@"
