#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export EXP3_PYTHON="${IMAGE_POINT_PYTHON:-${EXP3_PYTHON:-python}}"
exec bash "$ROOT/scripts/run_cadquery.sh" "$@"
