"""Same-protocol comparison against granular-ball baselines.

Two reporting modes, as agreed:

  own_cardinality.csv   each baseline evaluated on the subset it chooses itself
                        (its size is data- and threshold-driven, not fixed)
  truncated_at_k.csv    every method truncated to the same budget k, so the
                        comparison is at matched cardinality

Baselines
  gbnrs    GBNRS / CFS attribute reduction (references/CFS). Returns a subset
           only; a ranking is reconstructed from the removal order and is
           therefore *not* a native output.
  sfs_gbc  SFS-GBC two-stage framework (references/SFS-GBC). Returns both a
           subset (`reduction`) and a native Granularity-Consistency ranking
           (`GC_sort`). Only own_cardinality evaluates the full selector.
           Truncated rows evaluate Stage I GC alone.

All methods select on the same training subsample produced by
`protocol.fit_rows`, and are evaluated on the same held-out test split with
the same 64-tree balanced random forest.

Selection time, model fit time and per-row predict time are recorded
separately; they are never summed into a single "total".
"""
import argparse, importlib.machinery, importlib.util, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_io import load_bundle                      # noqa: E402
from gbfs.protocol import fit_rows                   # noqa: E402
from gbfs.reporting import assess                    # noqa: E402
from gbfs.selector import LocalSelector              # noqa: E402

REFS = ROOT.parent / "references"


def load_module(name, path):
    loader = importlib.machinery.SourceFileLoader(name, str(path))
    spec = importlib.util.spec_from_loader(name, loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- baselines
def gbnrs_select(gbnrs, X, y, purity_threshold=0.95):
    """Replicates GBNRS.get_attribute_reduction while recording removal order.

    The upstream function returns only the surviving set. We copy its loop
    verbatim and log the order in which attributes were dropped, so a ranking
    can be reconstructed. The loop body is unchanged; only `order.append(i)`
    was added.
    """
    data = np.hstack((X.astype(float), y.reshape(-1, 1).astype(float)))
    num, dim = data[:, :-1].shape
    data = np.hstack((data, np.arange(num).reshape(num, 1)))

    gb = gbnrs.GBList(data, original_gb=True)
    gb.init_granular_balls()
    gb.del_balls(num_data=2)
    gb.re_k_means()
    gb.del_balls(purity=1)

    attrs = list(range(data.shape[1] - 2))
    order = []
    for i in range(data.shape[1] - 2):
        if len(attrs) <= 1:
            break
        pos = attrs.index(i)
        attrs.remove(i)
        division = gb.re_division(pos)
        purity = [round(ball.purity, 3) for ball in division]
        if np.mean(purity) >= purity_threshold:
            order.append(i)
            gb = gbnrs.GBList(np.hstack((data[:, attrs], data[:, -2:])), original_gb=True)
            gb.init_granular_balls()
            gb.del_balls(num_data=3)
            gb.re_k_means()
            gb.del_balls(purity=1)
        else:
            attrs.append(i)
            attrs.sort()

    kept = sorted(attrs)
    # Surviving fields first, then dropped fields in reverse removal order
    # (the later a field was dropped, the more useful it was).
    ranking = kept + [i for i in reversed(order) if i not in kept]
    ranking += [i for i in range(X.shape[1]) if i not in ranking]
    return kept, ranking


def sfsgbc_select(sfs, X, y, sigma=1.3, lanbda=0.96):
    """Runs SFS-GBC at one (sigma, lanbda) and returns subset plus native ranking."""
    df = pd.DataFrame(X, columns=[f"f{j}" for j in range(X.shape[1])])
    df["Class"] = y
    model = sfs.SFS_GBC(data=df)
    results = model.run(sigmas=np.array([sigma]), lanbda=lanbda)
    kept = sorted(int(i) for i in results[0])
    best = int(np.argmax(model.GC_list))
    ranking = [best] + [int(i) for i in model.GC_sort]
    ranking += [i for i in range(X.shape[1]) if i not in ranking]
    return kept, ranking


# ---------------------------------------------------------------- evaluation
def evaluate(Xtr, ytr, Xte, yte, class_names, idx, seed, repeats=3):
    fits, preds = [], []
    model = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        model = RandomForestClassifier(n_estimators=64, n_jobs=1, random_state=seed,
                                       class_weight="balanced").fit(Xtr[:, idx], ytr)
        fits.append(time.perf_counter() - t0)
        t0 = time.perf_counter(); model.predict(Xte[:, idx])
        preds.append((time.perf_counter() - t0) / len(Xte) * 1e6)
    score, _, _ = assess(yte, model.predict(Xte[:, idx]), class_names, [])
    return dict(macro_f1=score["macro_f1"], attack_recall=score["attack_recall"],
                fit_s=float(np.median(fits)), predict_us=float(np.median(preds)))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data/demo")
    p.add_argument("--out", default="runs/gb_compare")
    p.add_argument("--seeds", nargs="+", type=int, default=[17, 37, 47])
    p.add_argument("--budgets", nargs="+", type=int, default=[2, 3, 5, 8])
    p.add_argument("--sigma", type=float, default=1.3)
    p.add_argument("--lanbda", type=float, default=0.96)
    p.add_argument("--skip", nargs="*", default=[], help="baselines to skip: gbnrs sfs_gbc")
    a = p.parse_args(argv)

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    bundle = load_bundle(a.data)
    names = list(bundle.feature_names); classes = list(bundle.class_names)
    gbnrs = None if "gbnrs" in a.skip else load_module("GBNRS", REFS / "CFS" / "GBNRS.py")
    sfs = None if "sfs_gbc" in a.skip else load_module("sfsgbc", REFS / "SFS-GBC" / "MAIN")

    trunc, own = [], []
    with threadpool_limits(limits=1):
        for seed in a.seeds:
            ids = fit_rows(bundle.y_train, 0.8, seed)
            Xtr, ytr = bundle.X_train[ids], bundle.y_train[ids]
            print(f"\n== seed {seed}: fit rows {len(ids)}, test rows {len(bundle.X_test)} ==")

            # ours: its own cardinality *is* the budget
            for k in a.budgets:
                t0 = time.perf_counter()
                idx = LocalSelector(k, "purity", True, seed, min_leaf=32, purity_limit=.93,
                                    max_depth=10, max_iter=15, purity_mode="gain").fit(
                                        Xtr, ytr, names).selected_
                sel_s = time.perf_counter() - t0
                m = evaluate(Xtr, ytr, bundle.X_test, bundle.y_test, classes, list(idx), seed)
                trunc.append(dict(method="gb_purity", seed=seed, k=k, mode="matched",
                                  n_fields=len(idx), selection_s=sel_s, **m))
                print(f"  gb_purity k={k}  fields={len(idx)}  f1={m['macro_f1']:.4f}  "
                      f"select={sel_s:.2f}s")

            # reference ceiling
            m = evaluate(Xtr, ytr, bundle.X_test, bundle.y_test, classes,
                         list(range(len(names))), seed)
            own.append(dict(method="all_features", seed=seed, n_fields=len(names),
                            selection_s=0.0, **m))
            print(f"  all_features  fields={len(names)}  f1={m['macro_f1']:.4f}")

            # baselines
            for tag, fn in (("gbnrs", None if gbnrs is None else
                             lambda: gbnrs_select(gbnrs, Xtr, ytr)),
                            ("sfs_gbc", None if sfs is None else
                             lambda: sfsgbc_select(sfs, Xtr, ytr, a.sigma, a.lanbda))):
                if fn is None:
                    continue
                t0 = time.perf_counter()
                kept, ranking = fn()
                sel_s = time.perf_counter() - t0
                m = evaluate(Xtr, ytr, bundle.X_test, bundle.y_test, classes, kept, seed)
                own.append(dict(method=tag, seed=seed, n_fields=len(kept),
                                selection_s=sel_s, **m))
                print(f"  {tag} own  fields={len(kept)}  f1={m['macro_f1']:.4f}  "
                      f"select={sel_s:.1f}s  {[names[i] for i in kept]}")
                for k in a.budgets:
                    idx = ranking[:k]
                    m2 = evaluate(Xtr, ytr, bundle.X_test, bundle.y_test, classes, idx, seed)
                    ranking_source = "stage1_gc" if tag == "sfs_gbc" else "reconstructed_removal"
                    trunc.append(dict(method=tag, seed=seed, k=k, mode="truncated",
                                      ranking_source=ranking_source,
                                      n_fields=len(idx), selection_s=sel_s, **m2))
                    print(f"    {tag} truncated k={k}  f1={m2['macro_f1']:.4f}")

    pd.DataFrame(own).round(6).to_csv(out / "own_cardinality.csv", index=False)
    pd.DataFrame(trunc).round(6).to_csv(out / "truncated_at_k.csv", index=False)

    print("\n== 自身基数下的精度（own cardinality）==")
    t = pd.DataFrame(own)
    print(t.groupby("method").agg(n_fields=("n_fields", "mean"), f1=("macro_f1", "mean"),
                                  sd=("macro_f1", "std"), select_s=("selection_s", "mean")
                                  ).round(4).to_string())
    print("\n== 截断到同一预算 k（matched cardinality）==")
    u = pd.DataFrame(trunc)
    print(u.pivot_table(index="method", columns="k", values="macro_f1", aggfunc="mean").round(4).to_string())
    print(f"\nwrote {out}/own_cardinality.csv, {out}/truncated_at_k.csv")


if __name__ == "__main__":
    main()
