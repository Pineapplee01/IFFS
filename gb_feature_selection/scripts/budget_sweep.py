"""Sweep the field budget k and record test Macro-F1 for every method.

Purpose: the current fixtures fix k=5, which is below the intrinsic dimension of
the generator (18 columns, numerical rank 17, ~10 independent directions after
removing one exact and one near duplicate). A single k cannot separate "the
method picks badly" from "five fields are simply not enough". This script makes
the budget the independent variable.

Usage:
    python scripts/budget_sweep.py --data data/demo --config configs/demo.json \
        --out runs/budget_sweep --budgets 3 5 7 9 12 15 18
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_io import load_bundle                      # noqa: E402
from gbfs.experiment import fit, evaluate, configuration   # noqa: E402


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data/demo")
    p.add_argument("--config", default="configs/demo.json")
    p.add_argument("--out", default="runs/budget_sweep")
    p.add_argument("--budgets", nargs="+", type=int, default=[3, 5, 7, 9, 12, 15, 18])
    return p.parse_args(argv)


def main(argv=None):
    a = parse(argv)
    bundle = load_bundle(a.data)
    base = configuration(a.config)
    out = Path(a.out)
    n_features = len(bundle.feature_names)
    budgets = sorted({min(b, n_features) for b in a.budgets})
    print(f"data={a.data}  n_features={n_features}  seeds={base['seeds']}  "
          f"trees={base['n_trees']}  budgets={budgets}")

    rows, granularity = [], []
    with threadpool_limits(limits=1):
        for k in budgets:
            run_dir = out / f"k{k:02d}"
            cfg = {**base, "fallback_k": k}
            fit(bundle, cfg, run_dir)
            evaluate(bundle, run_dir)
            res = pd.read_csv(run_dir / "result.csv")
            res = res[res.split == "test"]
            for method, frame in res.groupby("method"):
                rows.append(dict(budget=k, method=method,
                                 macro_f1_mean=float(frame.macro_f1.mean()),
                                 macro_f1_std=float(frame.macro_f1.std(ddof=1)) if len(frame) > 1 else np.nan,
                                 attack_recall_mean=float(frame.attack_recall.mean()),
                                 n_seeds=len(frame),
                                 n_fields=int(frame.k.iloc[0])))
            traj = pd.read_csv(run_dir / "trajectory.csv")
            traj = traj[traj.method == "gb_purity"]
            granularity.append(dict(budget=k, n_leaves_total=int(traj.n_leaves.sum()),
                                    supervised_stops=int(traj.supervised_stops.sum())))
            print(f"  k={k:2d} done  "
                  f"gb_purity={rows[-7]['macro_f1_mean'] if len(rows) >= 7 else float('nan'):.4f}")

    pd.DataFrame(rows).to_csv(out / "sweep.csv", index=False)
    pd.DataFrame(granularity).to_csv(out / "granularity.csv", index=False)

    table = pd.DataFrame(rows).pivot(index="method", columns="budget", values="macro_f1_mean")
    print("\n== test Macro-F1 by budget ==")
    print(table.round(4).to_string())
    print("\n== marginal gain of one more field (gb_purity) ==")
    gp = table.loc["gb_purity"]
    for prev, cur in zip(gp.index[:-1], gp.index[1:]):
        print(f"  k={prev:2d} -> {cur:2d}  {gp[cur] - gp[prev]:+.4f}")
    print(f"\nwrote {out/'sweep.csv'}")


if __name__ == "__main__":
    main()
