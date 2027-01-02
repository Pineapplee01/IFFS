#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/miniconda3/envs/gb-demo/bin:$PATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
protocol=full3
if [[ "${1:-}" == --boundary ]]; then protocol=boundary; fi
if [[ "${1:-}" == --hierarchy ]]; then protocol=hierarchy; fi
if [[ "${1:-}" == --forward ]]; then protocol=forward; fi
if [[ "${1:-}" == --compare ]]; then protocol=compare; fi
if [[ "${1:-}" == --reliable-* ]]; then protocol=reliable; fi
if [[ $# == 0 || "$1" == --holdout* ]]; then protocol=holdout; fi
export IFFS_OUT="runs/${protocol}_$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p runs
mkdir "$IFFS_OUT"
echo "Full cohort results: $IFFS_OUT"
if [[ "$protocol" == boundary ]]; then
    export CUDA_VISIBLE_DEVICES="" NUMEXPR_NUM_THREADS=1 IFFS_FIT_THREADS=1
    export IFFS_REGISTRIES="${IFFS_REGISTRIES:-$HOME/panyunze/projects/IFFS/gb_feature_selection/runs}"
    shift
    module=scripts.boundary_run
    if [[ "${1:-}" == evaluate ]]; then module=scripts.boundary_fit; shift; fi
    if [[ "${1:-}" == null ]]; then module=scripts.boundary_null; shift; fi
    if [[ "${1:-}" == timing ]]; then module=scripts.boundary_bench; shift; fi
    ionice -c 2 -n 7 nice -n 18 python -u -m "$module" "$@" | tee "$IFFS_OUT/study.log"
    exit 0
fi
if [[ "$protocol" == hierarchy ]]; then
    export CUDA_VISIBLE_DEVICES="" NUMEXPR_NUM_THREADS=1 IFFS_FIT_THREADS=1
    export IFFS_REGISTRIES="${IFFS_REGISTRIES:-$HOME/panyunze/projects/IFFS/gb_feature_selection/runs}"
    shift
    module=scripts.hierarchy_server
    if [[ "${1:-}" == attack ]]; then module=scripts.hierarchy_attack; shift; fi
    ionice -c 2 -n 7 nice -n 18 python -u -m "$module" "$@" | tee "$IFFS_OUT/study.log"
    exit 0
fi
if [[ "$protocol" == forward ]]; then
    export CUDA_VISIBLE_DEVICES="" NUMEXPR_NUM_THREADS=1
    export IFFS_REGISTRIES="${IFFS_REGISTRIES:-$HOME/panyunze/projects/IFFS/gb_feature_selection/runs}"
    shift
    module=scripts.forward_run
    if [[ "$1" == factorial ]]; then module=scripts.forward_factorial; shift; fi
    if [[ "$1" == geometry ]]; then module=scripts.forward_geometry; shift; fi
    if [[ "${1:-}" == more ]]; then module=scripts.forward_more; shift; fi
    ionice -c 2 -n 7 nice -n 18 python -u -m "$module" "$@" | tee "$IFFS_OUT/study.log"
    exit 0
fi
if [[ "$protocol" == compare ]]; then
    export CUDA_VISIBLE_DEVICES="" NUMEXPR_NUM_THREADS=1
    export IFFS_REGISTRIES="${IFFS_REGISTRIES:-$HOME/panyunze/projects/IFFS/gb_feature_selection/runs}"
    shift
    module=scripts.compare
    if [[ "$1" == prefix ]]; then module=scripts.compare_prefix; fi
    if [[ "$1" == extra || "$1" == match ]]; then module=scripts.compare_extra; fi
    ionice -c 2 -n 7 nice -n 18 python -u -m "$module" "$@" | tee "$IFFS_OUT/study.log"
    exit 0
fi
if [[ "$protocol" == reliable ]]; then
    export CUDA_VISIBLE_DEVICES="" NUMEXPR_NUM_THREADS=1
    export IFFS_REGISTRIES="${IFFS_REGISTRIES:-$HOME/panyunze/projects/IFFS/gb_feature_selection/runs}"
    case "$1" in
        --reliable-select) module=gbfs.holdout.reliable_run;;
        --reliable-eval) module=gbfs.holdout.reliable_eval;;
        *) exit 2;;
    esac
    shift
    ionice -c 2 -n 7 nice -n 18 python -u -m "$module" "$@" | tee "$IFFS_OUT/study.log"
    exit 0
fi
if [[ "$protocol" == holdout ]]; then
    export CUDA_VISIBLE_DEVICES="" NUMEXPR_NUM_THREADS=1
    export PYTHONPATH="$PWD/runs/safe_deps_v1:${PYTHONPATH:-}"
    case "${1:---holdout}" in
        --holdout|--holdout-register)
            ionice -c 2 -n 7 nice -n 18 python -u -m scripts.holdout_registry | tee "$IFFS_OUT/registry.log"
            if [[ "${1:-}" == --holdout-register ]]; then exit 0; fi
            registry="$IFFS_OUT";;
        --holdout-eval) registry="${2:?registry path required}";;
        *) exit 2;;
    esac
    ionice -c 2 -n 7 nice -n 18 python -u -m scripts.holdout_eval "$registry" | tee "$IFFS_OUT/eval.log"
    exit 0
fi
if [[ "${1:-}" =~ ^--e123-(cost|regions|shift|matched)$ ]]; then
    export CUDA_VISIBLE_DEVICES="" NUMEXPR_NUM_THREADS=1
    module="e123_${BASH_REMATCH[1]}"
    shift
    ionice -c 3 nice -n 18 python -u -m "scripts.$module" "$@" | tee "$IFFS_OUT/study.log"
    exit 0
fi
if [[ "${1:-}" == "--c1" ]]; then
    shift
    nice -n 10 python -u -m scripts.c1_ablation "$@" | tee "$IFFS_OUT/c1.log"
    nice -n 10 python -u -m scripts.c1_ablation --export "$IFFS_OUT" | tee "$IFFS_OUT/export.log"
    exit 0
fi
if [[ "${1:-}" == "--p2" ]]; then
    shift
    nice -n 10 python -u -m scripts.p2_crossfit "$@" | tee "$IFFS_OUT/p2.log"
    exit 0
fi
if [[ "${1:-}" == "--p1" ]]; then
    shift
    nice -n 10 python -u -m scripts.p1_curve "$@" | tee "$IFFS_OUT/p1.log"
    exit 0
fi
if [[ "${1:-}" == "--complement-audit" ]]; then
    export SWAP_OUT="$IFFS_OUT"
    export COMPLEMENT_SRC="${2:?pass the complement run directory relative to gb_feature_selection}"
    nice -n 10 python -u -m scripts.complement_audit | tee "$IFFS_OUT/audit.log"
    exit 0
fi
if [[ "${1:-}" == "--complement" ]]; then
    export SWAP_OUT="$IFFS_OUT"
    nice -n 10 python -u -m scripts.complement | tee "$IFFS_OUT/complement.log"
    exit 0
fi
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
