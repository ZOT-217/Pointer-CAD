#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export EXP3_PYTHON="${IMAGE_POINT_PYTHON:-/mnt/afs/L202500475/runtime/model/utonia-small/bin/python}"
exec bash "$ROOT/scripts/run_cadquery.sh" "$@"
