#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export EXP3_PYTHON="${IMAGE_POINT_PYTHON:-/mnt/afs/L202500475/experiments/runtime/utonia-small/bin/python}"
exec bash "$ROOT/scripts/run_exp3.sh" "$@"
