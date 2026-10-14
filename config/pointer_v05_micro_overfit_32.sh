#!/usr/bin/env bash
# Conditional configuration only. Launch after a separate B3 32-record release
# has been admitted and the user authorizes the micro-overfit experiment.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
B4_RUN_OUTPUT=${B4_RUN_OUTPUT:-outputs/pointer-v05-micro-overfit-32}
mkdir -p "$B4_RUN_OUTPUT/logs"
B4_LOG="$B4_RUN_OUTPUT/logs/launch-$(date -u +%Y%m%dT%H%M%SZ)-$$.log"
exec > >(tee -a "$B4_LOG") 2>&1
: "${B3_RELEASE:?Set the separately admitted immutable 32-record release path}"
: "${B3_ANCHORS:?Set its explicit trusted A-line admission-anchor manifest}"
: "${B3_COMPILER_COMMIT:?Set the separately accepted B3 extension commit}"
B3_SOURCE=${B3_SOURCE:-../cadquery2crs-pointer-v02}
B4_CORPUS_ROOT=${B4_CORPUS_ROOT:-../cadquery2crs-corpus}
: "${B4_ARROW_ROOT:?Set the local Zero-To-CAD-100k Arrow dataset root}"
: "${B4_MODEL_ROOT:?Set the local Qwen2.5-VL-3B-Instruct checkpoint root}"
: "${B4_VERIFIER_PYTHON:?Set the B3 Python 3.11 environment executable}"
B4_PYTHON=${B4_PYTHON:-python}
exec "$B4_PYTHON" -u scripts/train_provisional_v2_vlm.py \
  --certified-release "$B3_RELEASE" --anchors "$B3_ANCHORS" \
  --b3-source "$B3_SOURCE" --b3-compiler-commit "$B3_COMPILER_COMMIT" \
  --verifier-python "$B4_VERIFIER_PYTHON" \
  --corpus-root "$B4_CORPUS_ROOT" \
  --image-index config/stage2_expanded9k_zero2cad_arrow_index.json \
  --image-certification docs/audits/2026-10-07-stage2-expanded9k-vlm-pilot-handoff/image_mapping_9087.json \
  --arrow-root "$B4_ARROW_ROOT" \
  --model "$B4_MODEL_ROOT" \
  --expected-records 32 --seed 20261014 --lr 0.0001 \
  --accumulation 8 --epochs 8 --max-steps 512 --output "$B4_RUN_OUTPUT" "$@"
