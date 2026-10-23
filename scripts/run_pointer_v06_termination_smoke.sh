#!/usr/bin/env bash
# Run only inside the GPU job that the user has already started manually.
set -euo pipefail
phase=${1:?Usage: bash scripts/run_pointer_v06_termination_smoke.sh baseline|parity|optimized OUTPUT_PREFIX}
output_prefix=${2:?Supply a fresh absolute output prefix}
case "$phase" in baseline|parity|optimized) ;; *) exit 64 ;; esac
repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo_root"
inference_python=${POINTER_V06_INFERENCE_PYTHON:-/root/miniconda/envs/PointerCAD/bin/python}
checkpoint=${POINTER_V06_CHECKPOINT:-/mnt/afs/L202500475/experiments/pointer-v06-b4-train2k-20261021/training/train2k-ddp2-owner-state-context/step-00010966.pt}
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ "$phase" == parity ]]; then
  [[ ! -e "$output_prefix" && ! -e "$output_prefix.console.log" ]]
  timeout --kill-after=15s 8m "$inference_python" -u scripts/check_pointer_v06_cache.py \
    --checkpoint "$checkpoint" --device cuda:0 --output-dir "$output_prefix" \
    2>&1 | tee "$output_prefix.console.log"
  exit "${PIPESTATUS[0]}"
fi
cache=off
grammar=reference
if [[ "$phase" == optimized ]]; then cache=action; grammar=cached; fi
for mode in image_to_cad continue_from_state; do
  destination="$output_prefix-$mode"
  [[ ! -e "$destination" && ! -e "$destination.console.log" ]]
  set +e
  timeout --kill-after=15s 8m "$inference_python" -u scripts/benchmark_pointer_v06_freegen.py smoke \
    --mode "$mode" --checkpoint "$checkpoint" --device cuda:0 --prefix-actions 2 \
    --max-actions 1 --max-atoms-per-action 384 --max-qwen-tokens 8192 \
    --sample-timeout-seconds 300 --diagnose-sketch \
    --qwen-cache "$cache" --grammar-runtime "$grammar" --output-dir "$destination" \
    2>&1 | tee "$destination.console.log"
  statuses=("${PIPESTATUS[@]}")
  set -e
  if [[ ${statuses[1]} -ne 0 ]]; then exit "${statuses[1]}"; fi
  # Exit 2 means a recorded incomplete/failed generation, not a retry request.
  if [[ ${statuses[0]} -ne 0 && ${statuses[0]} -ne 2 ]]; then exit "${statuses[0]}"; fi
done
