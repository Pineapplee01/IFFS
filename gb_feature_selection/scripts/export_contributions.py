"""Export full per-group aggregates using only frozen outer development rows."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from gbfs.balls import Grouping
from gbfs.information import conditional_entropy
from scripts.industrial_cv3 import OPTIONS
from scripts.safe_rank import encode
from scripts.safe_registry import SEEDS, file_hash


def pieces(g, y, candidate, control):
    """Independent check via separate contingency tables for each occupied group."""
    n = len(y)
    classes = int(y.max()) + 1
    order = np.argsort(g, kind='stable')
    sizes = np.bincount(g)
    assert sizes.min() > 0 and sizes.sum() == n
    radix = int(candidate.max()) + 1
    joint = control.astype(np.int64) * radix + candidate
    offset = 0
    for leaf, size in enumerate(sizes):
        rows = order[offset:offset + size]
        offset += size
        before = conditional_entropy(y[rows], control[rows], classes)
        after = conditional_entropy(y[rows], joint[rows], classes)
        gain = (before - after) * size / n
        assert gain >= -1e-10
        yield dict(group=leaf, support=int(size), before=before, after=after, bits=gain)


def replay(base, ds, seed, fold, records):
    root = base / ds
    tag = f'{seed}_{fold}'
    split = root / (tag + '.npy')
    digest = file_hash(split)
    ix = np.flatnonzero(np.load(split) != 2)
    meta = json.loads((root / 'registry.json').read_text())
    y = np.load(root / 'y.npy')[ix]
    x = np.load(root / 'data.npy', mmap_mode='r')
    z, q, names, _ = encode(x, ix, meta['names'])
    ranks = json.loads((root / f'{tag}_ranks.json').read_text())['refit']
    assert names == ranks['names']
    rows = []
    for row in records:
        assert row['sha'] == digest and len(ix) == row['train']
        mode, k = row['mode'], row['k']
        ranking = ranks['ranks'][mode]
        prefix = ranking['order'][:k - 1]
        j = ranking['order'][k - 1]
        assert names[j] == row['field'] and names.index(row['control']) in prefix
        g = np.zeros(len(y), dtype=np.int64)
        if mode != 'CMIM':
            a = z[prefix][:, ix].T.copy()
            kind = 'geometry' if mode == 'geometry' else 'purity'
            g = Grouping(kind, OPTIONS, 42).fit(a, y).predict(a)
        block = list(pieces(g, y, q[j], q[names.index(row['control'])]))
        assert len(block) == row['groups']
        target = ranking['trace'][k - 1][1]
        assert abs(sum(v['bits'] for v in block) - target) < 1e-8
        assert abs(block[row['top_group']]['bits'] - row['top_bits']) < 1e-8
        rows.extend(dict(ds=ds, seed=seed, fold=fold, mode=mode, k=k, score=target, **v)
                    for v in block)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('base', type=Path, help='Frozen --safe output directory')
    parser.add_argument('report', type=Path, help='Natural comparison report directory')
    parser.add_argument('output', type=Path)
    parser.add_argument('--jobs', type=int, default=6)
    args = parser.parse_args()
    summary = pd.read_csv(args.report / 'explanations.csv')
    groups = summary.groupby(['ds', 'seed', 'fold'])
    assert len(groups) == 2 * len(SEEDS) * 3 and groups.size().eq(6).all()
    batches = Parallel(n_jobs=args.jobs)(delayed(replay)(args.base, *key, df.to_dict('records'))
                                         for key, df in groups)
    data = pd.DataFrame([entry for batch in batches for entry in batch])
    data.to_csv(args.output, index=False, mode='x', float_format='%.17g')
    print(len(data), 'group rows for', len(summary), 'selections')
