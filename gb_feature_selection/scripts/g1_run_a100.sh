#!/usr/bin/env bash
# Isolated G1 launcher. g1_prepare.py stages this at scripts/run_a100.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/miniconda3/envs/gb-demo/bin:$PATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=""
[[ "${1:-}" == "--g1" ]] || { echo "Usage: bash gb_feature_selection/scripts/run_a100.sh --g1 [--smoke]"; exit 2; }
shift
export IFFS_OUT="runs/full3_$(date +%Y%m%d_%H%M%S)_$$"
mkdir "$IFFS_OUT"
echo "Full cohort results: $IFFS_OUT"
nice -n 15 python -B -u -m scripts.g1_generation "$@" | tee "$IFFS_OUT/g1.log"
nice -n 15 python -B -u -m scripts.g1_generation --export "$IFFS_OUT" | tee "$IFFS_OUT/export.log"

