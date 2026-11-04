#!/usr/bin/env bash
export CAD_DATA_ROOT=/mnt/afs/260010167/cad-mllm-stageone-workspace/mixed500k-v3-unified-token-final-20261104
export CAD_MLLM_AOSS_MIRROR="$CAD_DATA_ROOT/assets/aoss"
export CAD_MLLM_LOCAL_ASSET_MAP="$CAD_DATA_ROOT/assets/local-asset-map.json"
export QWEN35_RUNTIME=/mnt/afs/260010167/cad-mllm-stageone-workspace/ddp-exp1-exp3-20261103/environment/runtime-extra
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
