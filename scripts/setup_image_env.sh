#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
conda env create -f environment.yml
conda run --no-capture-output -n pcad-image python -m pip install --no-build-isolation \
  "${PCAD_CAUSAL_WHEEL:-causal-conv1d==1.7.0}"
conda run --no-capture-output -n pcad-image python -m pip check
