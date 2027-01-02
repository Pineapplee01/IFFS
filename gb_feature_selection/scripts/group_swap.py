"""Grouping-swap experiment on the safe_full cv3 protocol.

Question: does the granular-ball partition itself matter, or would any grouping
with the same number of cells give the same selection? Every ranker shares the
same train-only encoding, candidate codes, C++ gain kernel and tie rule as
scripts/safe_rank.py; only the grouping G and the scoring rule change.

Groupings (rebuilt on the ranker's own selected fields at every step):
  gb_gain   current V5 ball tree (purity-gain stop 0.07)
  gb_gini   ball tree, weighted Gini-drop stop 0.01
  gb_bic    ball tree, BIC stop
  geometry  ball tree without labels (size/depth limits only)
  km_m      K-means with M = leaves of gb_gini on the same fields
  tree_m    entropy decision tree with max_leaf_nodes = M, min leaf 32
  rand_m    random group ids, M groups
  gini_perm gb_gini after randomly permuting categorical code order
Scoring:
  ball      I(Y;Q_a | G)
  min       min_s I(Y;Q_a | G, Q_s)       (current V5 rule)
Baselines: MI, CMIM, joint = I(Y;Q_a | Q_S).

Reads the frozen safe_full run (SWAP_SRC) read-only; writes to SWAP_OUT.
"""
import json, os, sys, time, ctypes, subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.cluster import KMeans
from sklearn.tree import DecisionTreeClassifier
from gbfs.balls import BallTree
from gbfs.information import conditional_entropy
from scripts.industrial_cv3 import OPTIONS

SRC = Path(os.environ.get('SWAP_SRC', 'runs/full3_20261231_001413_1277185'))
DEST = Path(os.environ['SWAP_OUT'])
SEEDS = [int(s) for s in os.environ.get('SWAP_SEEDS', '42').split(',')]
FOLDS = [int(s) for s in os.environ.get('SWAP_FOLDS', '1,2,3').split(',')]
DATASETS = os.environ.get('SWAP_DS', 'X,Edge').split(',')
LIMIT = int(os.environ.get('SWAP_LIMIT', '8'))
BUDGETS = [int(s) for s in os.environ.get('SWAP_BUDGETS', '5,8').split(',')]
GROUPINGS = ['gb_gain', 'gb_gini', 'gb_bic', 'geometry', 'km_m', 'tree_m', 'rand_m', 'gini_perm']
RANKERS = [f'{g}:{s}' for g in GROUPINGS for s in ('ball', 'min')] + ['MI', 'CMIM', 'joint']
ONLY = os.environ.get('SWAP_RANKERS')
if ONLY: RANKERS = ONLY.split(',')


def lib():
    so = DEST / 'counts.so'
    if not so.exists():
        subprocess.run(['g++', '-O3', '-shared', '-fPIC', 'scripts/safe_counts.cpp', '-o', str(so)], check=True)
    h = ctypes.CDLL(str(so.resolve())); h.gains.restype = None
    return h


def tree(mode, A, y):
    opts = dict(OPTIONS, purity_mode='gain' if mode in ('gain', 'geometry') else mode)
    t = BallTree(**opts).fit(A, None if mode == 'geometry' else y)
    return t, t.predict(A)


def grouping(kind, A, y, cat_rows, perm_seed):
    """Return dense group ids and a diagnostic dict for the selected-field matrix A."""
    info = {}
    if kind in ('gb_gain', 'gb_gini', 'gb_bic', 'geometry'):
        t, g = tree({'gb_gain': 'gain', 'gb_gini': 'gini', 'gb_bic': 'bic', 'geometry': 'geometry'}[kind], A, y)
        info['stops'] = t.stops
    elif kind == 'gini_perm':
        B = A.copy()
        rng = np.random.default_rng(perm_seed)
        for col, n in cat_rows:
            codes = np.rint(B[:, col] * (n - 1)).astype(int)
            perm = rng.permutation(n)
            ok = codes >= 0
            B[ok, col] = perm[codes[ok]] / (n - 1)
        t, g = tree('gini', B, y)
        info['stops'] = t.stops
    else:
        t, ref = tree('gini', A, y)
        m = int(ref.max() + 1)
        info['matched_m'] = m
        if m <= 1:
            g = np.zeros(len(y), dtype=np.int64)
        elif kind == 'km_m':
            g = KMeans(n_clusters=m, n_init=1, random_state=42).fit_predict(A)
        elif kind == 'tree_m':
            dt = DecisionTreeClassifier(criterion='entropy', max_leaf_nodes=m, min_samples_leaf=OPTIONS['min_leaf'],
                                        random_state=42).fit(A, y)
            g = dt.apply(A)
        elif kind == 'rand_m':
            g = np.random.default_rng(42).integers(0, m, len(y))
        else:
            raise ValueError(kind)
    g = pd.factorize(g)[0].astype(np.int64)
    return g, info


def joint_ids(q, order):
    g = np.zeros(q.shape[1], dtype=np.int64)
    for j in order:
        g = pd.factorize(g * (int(q[j].max()) + 1) + q[j])[0].astype(np.int64)
    return g


def rank(z, q, y, ranker, cat_rows, h):
    from scripts.safe_rank import score
    order, trace = [], []
    vals = np.full(len(q), np.inf)
    C = int(y.max() + 1)
    kind, _, rule = ranker.partition(':')
    for step in range(LIMIT):
        t0 = time.monotonic()
        g = np.zeros(len(y), dtype=np.int64); info = {}
        if step == 0:
            vals = score(q, y, g, [None], [], h)
        elif ranker == 'MI':
            pass
        elif ranker == 'CMIM':
            vals = np.minimum(vals, score(q, y, g, [q[order[-1]]], order, h))
        elif ranker == 'joint':
            g = joint_ids(q, order)
            vals = score(q, y, g, [None], order, h)
        else:
            A = np.ascontiguousarray(z[order].T)
            cats = dict(cat_rows)
            rows = [(i, cats[j]) for i, j in enumerate(order) if j in cats]
            g, info = grouping(kind, A, y, rows, 1000 + step)
            controls = [None] if rule == 'ball' else [q[j] for j in order]
            vals = score(q, y, g, controls, order, h)
        vals[order] = -np.inf
        ties = np.flatnonzero(vals >= vals.max() - 1e-10)
        order.append(int(ties[0]))
        trace.append(dict(step=step + 1, groups=int(g.max() + 1), h_y_g=conditional_entropy(y, g, C),
                          best=float(vals.max()), ties=int(len(ties)), seconds=time.monotonic() - t0, **info))
    return order, trace


def load(ds, key):
    from scripts.safe_rank import encode
    root = SRC / ds
    meta = json.loads((root / 'registry.json').read_text())
    x = np.load(root / 'data.npy', mmap_mode='r')
    y = np.load(root / 'y.npy', mmap_mode='r')
    split = np.load(root / f'{key}.npy', mmap_mode='r')
    tr = np.flatnonzero(split != 2)
    z, q, names, params = encode(x, tr, meta['names'])
    frozen = json.loads((root / f'{key}_ranks.json').read_text())['refit']
    assert names == frozen['names'], 'encoding drifted from frozen safe_full run'
    cat_rows = [(j, params[n]['n']) for j, n in enumerate(names) if params[n]['kind'] == 'categorical']
    return np.ascontiguousarray(z[:, tr]), np.ascontiguousarray(q), np.asarray(y[tr]), names, cat_rows, frozen


def rank_job(ds, seed, fold, ranker):
    key = f'{seed}_{fold}'
    out = DEST / ds / f'{key}_{ranker.replace(":", "-")}_rank.json'
    if out.exists(): return
    out.parent.mkdir(parents=True, exist_ok=True)
    z, q, y, names, cat_rows, frozen = load(ds, key)
    t0 = time.monotonic()
    order, trace = rank(z, q, y, ranker, cat_rows, lib())
    check = {'gb_gain:min': 'V5', 'CMIM': 'CMIM', 'MI': 'MI', 'geometry:min': 'geometry'}.get(ranker)
    reproduced = None if check is None else order == frozen['ranks'][check]['order'][:LIMIT]
    out.write_text(json.dumps(dict(ds=ds, key=key, ranker=ranker, order=order, fields=[names[j] for j in order],
                                   trace=trace, seconds=time.monotonic() - t0, reproduces_frozen=reproduced)))
    print('ranked', ds, key, ranker, 'reproduces' if reproduced else '', reproduced, flush=True)


def eval_job(ds, key, cols):
    from scripts.safe_eval import classify
    tag = '-'.join(map(str, cols))
    out = DEST / ds / 'eval' / f'{key}_{tag}.json'
    if out.exists(): return
    out.parent.mkdir(parents=True, exist_ok=True)
    root = SRC / ds
    labels = json.loads((root / 'registry.json').read_text())['labels']
    y = np.load(root / 'y.npy', mmap_mode='r')
    split = np.load(root / f'{key}.npy', mmap_mode='r')
    tr, te = np.flatnonzero(split != 2), np.flatnonzero(split == 2)
    r = classify(root, key, 'refit', cols, tr, te, y, labels, 'RF')
    out.write_text(json.dumps(dict(cols=list(cols), labels=labels, **r)))
    print('evaluated', ds, key, tag, round(r['macro_f1'], 4), flush=True)


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    lib()
    n = int(os.getenv('SWAP_JOBS', '24'))
    jobs = [(d, s, f, r) for d in DATASETS for s in SEEDS for f in FOLDS for r in RANKERS]
    if '--eval-only' not in sys.argv:
        Parallel(n_jobs=n, batch_size=1)(delayed(rank_job)(*j) for j in jobs)
    if '--rank-only' in sys.argv: return
    todo = set()
    for d, s, f, r in jobs:
        rec = json.loads((DEST / d / f'{s}_{f}_{r.replace(":", "-")}_rank.json').read_text())
        for k in BUDGETS:
            todo.add((d, rec['key'], tuple(sorted(rec['order'][:k]))))
    Parallel(n_jobs=n, batch_size=1)(delayed(eval_job)(*t) for t in sorted(todo))


if __name__ == '__main__':
    main()
