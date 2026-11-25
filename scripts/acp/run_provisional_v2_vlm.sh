#!/usr/bin/env bash
set -euo pipefail

# Run manually inside an ACP allocation with the requested number of full H100s.
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
AFS_ROOT="${AFS_ROOT:-/mnt/afs/L202500475}"
STAGE="${1:?stage A, B or C required}"
shift
CORPUS="${CORPUS:-${AFS_ROOT}/cadquery2crs-corpus/stage2-expanded9k-v1}"
PROVISIONAL="${PROVISIONAL:-${AFS_ROOT}/experiments/stageone-vlm-v2-provisional-full-20261012}"
MODEL="${MODEL:-${AFS_ROOT}/hf-data/models/Qwen2.5-VL-3B-Instruct}"
ARROW_ROOT="${ARROW_ROOT:-${AFS_ROOT}/hf-data/datasets/Zero-To-CAD-100k}"
IMAGE_INDEX="${IMAGE_INDEX:-${ROOT}/config/stage2_expanded9k_zero2cad_arrow_index.json}"
IMAGE_CERTIFICATION="${IMAGE_CERTIFICATION:-${ROOT}/docs/audits/2026-10-07-stage2-expanded9k-vlm-pilot-handoff/image_mapping_9087.json}"
OUTPUT="${OUTPUT:-${AFS_ROOT}/experiments/stageone-vlm-v2-acp-${STAGE}}"
PYTHON_BIN="${PYTHON_BIN:-python}"
GATE_A_CHECKPOINT="${GATE_A_CHECKPOINT:-}"
GATE_A_VERIFICATION="${GATE_A_VERIFICATION:-}"
RESUME_EVIDENCE="${RESUME_EVIDENCE:-}"
GATE_B_REPORT="${GATE_B_REPORT:-}"
EXTREME_PROFILE="${EXTREME_PROFILE:-}"
export PYTHONPATH="${ROOT}/src:${ROOT}:${PYTHONPATH:+${PYTHONPATH}}"
export PYTHONUNBUFFERED=1

# Capture preflight, tracebacks and training output on AFS from the beginning.
# Each invocation (including resume/failure) gets its own directory. Keep exec
# below so torchrun's exit code and signal handling remain the job's own.
mkdir -p "${OUTPUT}/logs"
ATTEMPT_LOG_DIR="$(mktemp -d "${OUTPUT}/logs/launch-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")"
exec > >(tee "${ATTEMPT_LOG_DIR}/console.log") 2>&1
printf 'UTC start: %s\nStage: %s\nOutput: %s\nConsole log: %s\n' \
  "$(date -u +%FT%TZ)" "${STAGE}" "${OUTPUT}" "${ATTEMPT_LOG_DIR}/console.log"
printf 'Command:'
printf ' %q' bash "${ROOT}/scripts/acp/run_provisional_v2_vlm.sh" "${STAGE}" "$@"
printf '\nPython: %s\n' "${PYTHON_BIN}"

case "${STAGE}" in
  A)
    NPROC=2; EPOCHS=1; ACCUM=2; CHECKPOINT_EVERY=1; EVAL_ACTIONS=0; EVAL_EVERY=1
    EXTRA=(--limit-records 128 --max-actions 16 --max-steps 2 --max-wall-seconds 1800)
    ;;
  B)
    NPROC=2; EPOCHS=2; ACCUM=8; CHECKPOINT_EVERY=25; EVAL_ACTIONS=128; EVAL_EVERY=25
    EXTRA=(--limit-records 256 --max-wall-seconds 21600)
    [[ -n "${GATE_A_CHECKPOINT}" ]] || { echo 'Set GATE_A_CHECKPOINT from the 2-GPU A smoke' >&2; exit 1; }
    [[ -n "${GATE_A_VERIFICATION}" && -n "${RESUME_EVIDENCE}" ]] || {
      echo 'Set GATE_A_VERIFICATION and RESUME_EVIDENCE from 2-GPU A' >&2; exit 1;
    }
    ;;
  C)
    NPROC=4; EPOCHS=2; ACCUM=8; CHECKPOINT_EVERY=250; EVAL_ACTIONS=128; EVAL_EVERY=250
    EXTRA=(--max-wall-seconds 86400)
    [[ -n "${GATE_B_REPORT}" ]] || { echo 'Set GATE_B_REPORT from the held-out B evaluation' >&2; exit 1; }
    [[ -n "${EXTREME_PROFILE}" ]] || { echo 'Set EXTREME_PROFILE from full-H100 extreme backward' >&2; exit 1; }
    ;;
  *) echo 'Stage must be A, B or C' >&2; exit 1 ;;
esac

if [[ -e "${OUTPUT}/metrics.jsonl" ]]; then
  echo "Output already has training metrics: ${OUTPUT}. Set OUTPUT to a fresh AFS directory for this attempt." >&2
  exit 1
fi

# Fail before the expensive frozen-manifest hash if the ACP image lacks a
# runtime dependency or has incompatible CUDA extensions. Use this exact
# Python for both preflight and distributed training, regardless of PATH.
"${PYTHON_BIN}" "${ROOT}/scripts/check_provisional_v2_runtime.py" \
  --model "${MODEL}" --expected-gpus "${NPROC}"

GATE_ARGS=()
[[ -z "${GATE_A_CHECKPOINT}" ]] || GATE_ARGS+=(--gate-a-checkpoint "${GATE_A_CHECKPOINT}")
[[ -z "${GATE_A_VERIFICATION}" ]] || GATE_ARGS+=(--gate-a-verification "${GATE_A_VERIFICATION}")
[[ -z "${RESUME_EVIDENCE}" ]] || GATE_ARGS+=(--resume-evidence "${RESUME_EVIDENCE}")
[[ -z "${GATE_B_REPORT}" ]] || GATE_ARGS+=(--gate-b-report "${GATE_B_REPORT}")
[[ -z "${EXTREME_PROFILE}" ]] || GATE_ARGS+=(--extreme-profile "${EXTREME_PROFILE}")
"${PYTHON_BIN}" "${ROOT}/scripts/check_provisional_v2_launch.py" \
  --stage "${STAGE}" --provisional "${PROVISIONAL}" --corpus "${CORPUS}" \
  --image-index "${IMAGE_INDEX}" "${GATE_ARGS[@]}"
"${PYTHON_BIN}" "${ROOT}/scripts/check_provisional_v2_encoder_coverage.py" \
  --stage "${STAGE}" --provisional "${PROVISIONAL}" --corpus "${CORPUS}" \
  --output "${ATTEMPT_LOG_DIR}/encoder-coverage.json"
[[ -f "${MODEL}/model-00001-of-00002.safetensors" && -f "${MODEL}/model-00002-of-00002.safetensors" ]] || {
  echo 'Pinned Qwen model shards are missing' >&2; exit 1;
}
mkdir -p "${OUTPUT}"
cd "${ROOT}"
exec "${PYTHON_BIN}" -m torch.distributed.run --standalone --nproc_per_node="${NPROC}" \
  --log-dir "${ATTEMPT_LOG_DIR}/ranks" --redirects 3 --tee 3 \
  scripts/train_provisional_v2_vlm.py --corpus "${CORPUS}" --provisional "${PROVISIONAL}" \
  --image-index "${IMAGE_INDEX}" --image-certification "${IMAGE_CERTIFICATION}" \
  --arrow-root "${ARROW_ROOT}" --model "${MODEL}" --output "${OUTPUT}" \
  --epochs "${EPOCHS}" --accumulation "${ACCUM}" --workers 2 --lr 1e-4 \
  --checkpoint-every "${CHECKPOINT_EVERY}" --eval-actions "${EVAL_ACTIONS}" \
  --eval-every "${EVAL_EVERY}" "${EXTRA[@]}" "$@"
