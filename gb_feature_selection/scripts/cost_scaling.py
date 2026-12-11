"""Cost measurements for the field-budget method: selection and downstream.

Two CSVs are written under --out:

  selection_cost.csv  ball rebuild / prediction / scoring / total vs CMIM,
                      swept over rows (F fixed at 18) and over candidate
                      fields (n fixed at 10000)
  downstream_cost.csv forest fit and predict cost, all fields vs budget

Only selection time is compared in the first table; it excludes model fitting
and evaluation. Absolute milliseconds vary several-fold between runs on a
loaded machine, so compare ratios and shares, not absolute values.
"""
import argparse, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gbfs.selector import LocalSelector, Grouping      # noqa: E402
from gbfs.information import scores, filter_ranking    # noqa: E402


def frame(n, f, seed=0):
    """Same four-regime generator as data_io.demo, padded with noise fields."""
    rng = np.random.default_rng(seed)
    counts = np.array([.44, .25, .19, .12]) * n
    counts = counts.astype(int); counts[0] += n - counts.sum()
    y = np.repeat(np.arange(4), counts); rng.shuffle(y)
    duration = np.maximum(.004, rng.lognormal(np.array([-.2, -.38, .55, .16])[y], .60))
    packet = np.maximum(1, np.rint(rng.lognormal(np.array([2.0, 2.12, 3.25, 2.75])[y], .37)))
    rate = rng.lognormal(np.array([4.95, 4.97, 5.85, 5.48])[y], .34)
    gap = np.maximum(.01, rng.normal(1.1, .35, n) + (y == 1) * (duration < 1.35) * .82)
    burst = np.clip(rng.normal(np.array([.27, .37, .76, .49])[y], .14), 0, 1)
    up = np.clip(rng.normal(np.array([.53, .51, .38, .73])[y], .13), .01, .99)
    base = [duration, packet, rate, gap, burst, up, packet * rate * up]
    cols = base + [rng.normal(0, 1, n) for _ in range(max(0, f - len(base)))]
    x = np.stack(cols[:f], axis=1).astype(float)
    return x, y, [f"f{j}" for j in range(x.shape[1])]


def breakdown(x, y, k):
    """Split gb_purity selection into ball rebuild, ball prediction, and scoring."""
    build = predict = score = 0.0
    chosen = []
    for _ in range(k):
        cols = list(chosen)
        t0 = time.perf_counter()
        balls = Grouping("purity", dict(min_leaf=32, purity_limit=.93, max_depth=10,
                                        max_iter=15, purity_mode="gain"), 0).fit(x[:, cols], y)
        build += time.perf_counter() - t0
        t0 = time.perf_counter(); g = balls.predict(x[:, cols]); predict += time.perf_counter() - t0
        t0 = time.perf_counter(); vals, _, _ = scores(x, y, g, cols, True); score += time.perf_counter() - t0
        chosen.append(max(vals, key=lambda v: v[2])[0])
    return build, predict, score


def cmim_time(x, y, k):
    t0 = time.perf_counter(); filter_ranking(x, y, k, "cmim"); return time.perf_counter() - t0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="runs/cost")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--k", type=int, default=5)
    a = p.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = []

    def record(axis, n, f, x, y):
        parts = [breakdown(x, y, a.k) for _ in range(a.repeats)]
        b, pr, s = (float(np.median([q[i] for q in parts])) for i in range(3))
        tc = float(np.median([cmim_time(x, y, a.k) for _ in range(a.repeats)]))
        rows.append(dict(axis=axis, n=n, f=f, k=a.k, build_s=b, predict_s=pr, score_s=s,
                         total_s=b + pr + s, cmim_s=tc, ratio=(b + pr + s) / tc,
                         build_share=b / (b + pr + s)))
        print(f"{n:>7}{f:>5}{b*1000:>9.1f}{s*1000:>9.1f}{(b+pr+s)*1000:>9.1f}"
              f"{tc*1000:>9.1f}{(b+pr+s)/tc:>7.1f}x{b/(b+pr+s):>7.0%}")

    print(f"== selection cost, k={a.k}, median of {a.repeats} ==")
    print(f"{'n':>7}{'F':>5}{'build':>9}{'score':>9}{'total':>9}{'cmim':>9}{'ratio':>8}{'build%':>7}")
    for n in (2400, 10000, 40000):
        x, y, _ = frame(n, 18); record("by_n", n, 18, x, y)
    for f in (18, 59, 120):
        x, y, _ = frame(10000, f); record("by_f", 10000, f, x, y)
    pd.DataFrame(rows).round(6).to_csv(out / "selection_cost.csv", index=False)

    print("\n== downstream cost (n=20000, 64 trees) ==")
    x, y, names = frame(20000, 18)
    chosen = LocalSelector(a.k, "purity", True, 0, min_leaf=32, purity_limit=.93,
                           max_depth=10, max_iter=15, purity_mode="gain").fit(x, y, names).selected_
    probe = np.tile(x[:4000], (5, 1))
    down = []
    for tag, idx in (("all_fields", list(range(18))), ("budget", list(chosen))):
        fits, preds = [], []
        for _ in range(a.repeats):
            t0 = time.perf_counter()
            m = RandomForestClassifier(n_estimators=64, n_jobs=1, random_state=0,
                                       class_weight="balanced").fit(x[:, idx], y)
            fits.append(time.perf_counter() - t0)
            m.predict(probe[:200][:, idx])
            t0 = time.perf_counter(); m.predict(probe[:, idx])
            preds.append((time.perf_counter() - t0) / len(probe) * 1e6)
        nodes = sum(t.tree_.node_count for t in m.estimators_)
        down.append(dict(arm=tag, n_fields=len(idx), fit_s=float(np.median(fits)),
                         predict_us_per_row=float(np.median(preds)), nodes=nodes, trees=64, n=20000))
        print(f"{tag:12s} fields={len(idx):>2}  fit={np.median(fits):6.2f}s  "
              f"predict={np.median(preds):6.2f} us/row  nodes={nodes}")
    pd.DataFrame(down).round(4).to_csv(out / "downstream_cost.csv", index=False)
    print(f"\nselected fields: {[names[i] for i in chosen]}")
    print(f"wrote {out}/selection_cost.csv, {out}/downstream_cost.csv")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
