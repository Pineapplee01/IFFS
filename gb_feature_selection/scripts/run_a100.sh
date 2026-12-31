#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/panyunze/projects/IFFS/gb_feature_selection"
export PATH="$HOME/miniconda3/envs/gb-demo/bin:$PATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export IFFS_OUT="runs/full3_$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p runs
mkdir "$IFFS_OUT"
echo "Full cohort results: $IFFS_OUT"
if [[ "${1:-}" == "--natural" ]]; then
    if [[ ! -f runs/fullref_src/GBDH.txt ]]; then
        python -m scripts.natural_source
    fi
    nice -n 10 python -u -m scripts.natural_cv GBNRS SFS GBDH | tee "$IFFS_OUT/natural.log"
    nice -n 10 python -u -m scripts.natural_pair | tee "$IFFS_OUT/matched.log"
    nice -n 10 python -u -m scripts.natural_cases
    nice -n 10 python -u -m scripts.natural_report | tee "$IFFS_OUT/report.log"
    exit 0
fi
if [[ "${1:-}" == "--safe" || "${1:-}" == "--safe-register" ]]; then
    export PYTHONPATH="$PWD/runs/safe_deps_v1:${PYTHONPATH:-}"
    nice -n 10 python -u -m scripts.safe_registry | tee "$IFFS_OUT/registry.log"
    if [[ "$1" == "--safe" ]]; then
        nice -n 10 python -u -m scripts.safe_eval | tee "$IFFS_OUT/evaluate.log"
        nice -n 10 python -u -m scripts.safe_controls | tee "$IFFS_OUT/controls.log"
        nice -n 10 python -u -m scripts.safe_collisions | tee "$IFFS_OUT/collisions.log"
        nice -n 10 python -u -m scripts.safe_report | tee "$IFFS_OUT/audit.log"
    fi
    exit 0
fi
if [[ "${1:-}" == "--pair" ]]; then
    nice -n 10 python -u -m scripts.semantic_pair | tee "$IFFS_OUT/run.log"
    exit 0
fi
if [[ "${1:-}" != "--legacy" ]]; then
    nice -n 10 python -u -m scripts.semantic_cv "$@" | tee "$IFFS_OUT/run.log"
    exit 0
fi
echo "Legacy reproduction only: fixed Edge-14 and X-16 candidates"
python -u -m scripts.full_data | tee "$IFFS_OUT/prepare.log"
nice -n 10 python -u -m scripts.full_cv3 | tee "$IFFS_OUT/run.log"
python -m scripts.full_report | tee "$IFFS_OUT/audit.log"
