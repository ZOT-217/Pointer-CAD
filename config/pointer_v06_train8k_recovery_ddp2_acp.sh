#!/usr/bin/env bash
# Manually resume the prepared step-5000 recovery inside a two-H100 allocation.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export B4_V06_OUTPUT_ROOT=/mnt/afs/L202500475/experiments/pointer-v06-b4-train8k-20261025/training-recovery-20261026
OUTPUT="${B4_V06_OUTPUT_ROOT}/train8k-ddp2-owner-state-context"
[[ $# -eq 0 ]] || { echo 'This recovery accepts no arguments' >&2; exit 1; }
for REQUIRED in step-00005000.pt recovery-provenance.json; do
  [[ -f "${OUTPUT}/${REQUIRED}" ]] || {
    echo "Prepared recovery file is missing: ${OUTPUT}/${REQUIRED}" >&2; exit 1;
  }
done
exec bash "${ROOT}/config/pointer_v06_train8k_ddp2_acp.sh"
