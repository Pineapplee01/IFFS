"""Run the quick configuration under both stopping rules and tabulate the gap.

The absolute purity rule stops a node when its purity reaches ``purity_limit``.
On a C-class problem the tolerated impurity is ``1 - purity_limit`` for every C,
so a value calibrated on binary data fires only in the few pockets that happen
to be almost single-class. The gain rule stops when a split raises purity by
less than ``1 - purity_limit``, which keeps an operating range at any C.

This script runs the same seeds, trees and budget under both rules, then reports
(a) validation and test Macro-F1, (b) whether ``gb_purity`` still produces the
same field set as ``gb_geometry``, and (c) the leaf accounting of each tree.

    python scripts/purity_ablation.py --data data/demo --config configs/demo.json
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_io import load_bundle                      # noqa: E402
from gbfs.experiment import fit, evaluate, configuration   # noqa: E402

METRIC = "macro_f1"


def summarise(run_dir, mode):
    res = pd.read_csv(run_dir / "result.csv")
    out = (res.groupby(["split", "method"])[METRIC].agg(["mean", "std", "count"])
              .reset_index().rename(columns={"mean": "macro_f1_mean", "std": "macro_f1_std",
                                             "count": "seeds"}))
    out.insert(0, "purity_mode", mode)
    return out


def paired(run_dir, mode):
    """Per-seed difference of the supervised method against its own controls."""
    res = pd.read_csv(run_dir / "result.csv")
    rows = []
    for split, frame in res.groupby("split"):
        pivot = frame.pivot(index="seed", columns="method", values=METRIC)
        for control in ("gb_geometry", "all_features", "cmim", "gb_equal_m"):
            if "gb_purity" not in pivot or control not in pivot: continue
            diff = (pivot.gb_purity - pivot[control]).dropna().to_numpy()
            rows.append(dict(purity_mode=mode, split=split, against=control, seeds=len(diff),
                             median_diff=float(np.median(diff)),
                             min_diff=float(diff.min()), max_diff=float(diff.max())))
    return rows


def granularity(run_dir, mode):
    traj = pd.read_csv(run_dir / "trajectory.csv")
    traj = traj[traj.method.isin(["gb_purity", "gb_geometry"])]
    out = (traj.groupby("method")[["n_leaves", "supervised_stops", "size_stops",
                                   "depth_stops", "nosplit_stops"]].sum().reset_index())
    out.insert(0, "purity_mode", mode)
    return out


def selection_agreement(run_dir):
    """Does the supervised rule change *which* fields enter, or only their order?"""
    fields = pd.read_csv(run_dir / "fields.csv")
    same_set = same_order = []
    for _, frame in fields.groupby("seed"):
        pivot = frame.pivot(index="rank", columns="method", values="field")
        if not {"gb_purity", "gb_geometry"} <= set(pivot.columns): continue
        # all_features occupies every rank, so the budgeted methods leave NaN tail rows.
        pivot = pivot.dropna(subset=["gb_purity", "gb_geometry"])
        a, b = pivot.gb_purity.tolist(), pivot.gb_geometry.tolist()
        same_order.append(a == b)
        same_set.append(sorted(a) == sorted(b))
    if not same_set: return None, None
    return all(same_set), all(same_order)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/demo"))
    ap.add_argument("--config", default=str(ROOT / "configs/demo.json"))
    ap.add_argument("--out", default=str(ROOT / "runs/purity_ablation"))
    a = ap.parse_args()
    base, out = configuration(a.config), Path(a.out)
    bundle = load_bundle(a.data)
    summaries, pairs, grains, identity = [], [], {}, {}
    with threadpool_limits(limits=1):
        for mode in ("absolute", "gain"):
            run_dir = out / mode
            fit(bundle, {**base, "purity_mode": mode}, run_dir)
            evaluate(bundle, run_dir)
            summaries.append(summarise(run_dir, mode))
            pairs.extend(paired(run_dir, mode))
            grains[mode] = granularity(run_dir, mode)
            identity[mode] = selection_agreement(run_dir)

    out.mkdir(parents=True, exist_ok=True)
    table = pd.concat(summaries, ignore_index=True)
    table.to_csv(out / "comparison.csv", index=False)
    pd.DataFrame(pairs).to_csv(out / "paired_vs_controls.csv", index=False)
    pd.concat(grains.values(), ignore_index=True).to_csv(out / "granularity.csv", index=False)

    print("\n== Macro-F1 by stopping rule (test split) ==")
    wide = (table[table.split == "test"]
            .pivot(index="method", columns="purity_mode", values="macro_f1_mean"))
    print(wide.round(4).to_string())
    print("\n== does the supervised rule change the selected set / its order? ==")
    for mode, (same_set, same_order) in identity.items():
        print(f"  {mode:9s} same_set={same_set}  same_order={same_order}")
    print("\n== leaf accounting (summed over seeds and steps) ==")
    print(pd.concat(grains.values(), ignore_index=True).to_string(index=False))
    print("\n== paired per-seed difference vs controls ==")
    print(pd.DataFrame(pairs).round(4).to_string(index=False))
    print(f"\nWritten: {out/'comparison.csv'}")


if __name__ == "__main__":
    main()
