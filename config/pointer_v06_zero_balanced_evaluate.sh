#!/usr/bin/env bash
# Manual evaluation on a GPU already allocated by the user.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
EXPERIMENT=/mnt/afs/L202500475/experiment/pointer-v06-bplus-train500k-zero-balanced-20261027
PYTHON_BIN="${B4_V06_PYTHON_BIN:-/root/miniconda/envs/PointerCAD/bin/python}"
MODE="${1:?Use e1, dev128, dev512, termination, freegen, or final-test}"
STEP="${2:-62502}"
[[ $# -le 2 && "${STEP}" =~ ^[0-9]+$ ]] || exit 1
printf -v STEP8 '%08d' "${STEP}"
CHECKPOINT="${EXPERIMENT}/training/train500k-actions-ddp4-batch16-owner-state-context/step-${STEP8}.pt"
export PYTHONPATH="${ROOT}/src:${ROOT}:${PYTHONPATH:-}" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "${EXPERIMENT}/evaluation/logs"
LOG_DIR="$(mktemp -d "${EXPERIMENT}/evaluation/logs/${MODE}-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")"
exec > >(tee "${LOG_DIR}/console.log") 2>&1
cd "${ROOT}"
case "${MODE}" in
  e1|dev128|dev512)
    EXTRA=()
    [[ "${MODE}" == e1 ]] || EXTRA=(--split internal_dev --dev-record-limit "${MODE#dev}")
    exec "${PYTHON_BIN}" scripts/evaluate_pointer_v06_fixed_e1.py \
      --selection "${EXPERIMENT}/data/selection.json" --checkpoint "${CHECKPOINT}" \
      --report "${EXPERIMENT}/evaluation/${MODE}-step-${STEP8}.json" "${EXTRA[@]}"
    ;;
  termination)
    exec "${PYTHON_BIN}" scripts/probe_pointer_v06_termination.py \
      --manifest "${EXPERIMENT}/evaluation/termination-probe-manifest.json" \
      --checkpoint "${CHECKPOINT}" --sample-timeout-seconds 300 \
      --output-dir "${EXPERIMENT}/evaluation/termination-step-${STEP8}"
    ;;
  freegen)
    "${PYTHON_BIN}" scripts/benchmark_pointer_v06_freegen.py benchmark \
      --manifest "${EXPERIMENT}/evaluation/freegen-manifest.json" --checkpoint "${CHECKPOINT}" \
      --output-dir "${EXPERIMENT}/evaluation/freegen-step-${STEP8}" \
      --max-actions 64 --max-atoms-per-action 512 --max-qwen-tokens 8192 \
      --qwen-cache off --grammar-runtime reference --diagnose-sketch --sample-timeout-seconds 1800
    exec "${PYTHON_BIN}" scripts/evaluate_pointer_v06_freegen.py \
      --results "${EXPERIMENT}/evaluation/freegen-step-${STEP8}/results.jsonl" \
      --output "${EXPERIMENT}/evaluation/freegen-step-${STEP8}/geometry-metrics.jsonl"
    ;;
  final-test)
    CHECKPOINT="$("${PYTHON_BIN}" -c 'import json,sys; print(json.load(open(sys.argv[1]))["chosen"]["checkpoint"])' \
      "${EXPERIMENT}/evaluation/final-test/checkpoint-lock.json")"
    exec "${PYTHON_BIN}" scripts/evaluate_pointer_v06_fixed_e1.py \
      --selection "${EXPERIMENT}/data/selection.json" --checkpoint "${CHECKPOINT}" \
      --split official_test --evaluation-manifest "${EXPERIMENT}/evaluation/final-test/evaluation-manifest.json" \
      --report "${EXPERIMENT}/evaluation/final-test/teacher-forced.json"
    ;;
  *) echo "Unsupported evaluation mode ${MODE}" >&2; exit 1;;
esac
