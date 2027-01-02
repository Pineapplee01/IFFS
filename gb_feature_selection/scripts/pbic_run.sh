#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/miniconda3/envs/gb-demo/bin:$PATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
export IFFS_OUT="runs/pbic_$(date +%Y%m%d_%H%M%S)_$$"
mkdir "$IFFS_OUT"
echo "$IFFS_OUT"
case "$1" in select|evaluate|audit|dual|edge) module="scripts.pbic_$1";; *) exit 2;; esac
shift
ionice -c 3 nice -n 18 python -u -m "$module" "$@" | tee "$IFFS_OUT/study.log"
