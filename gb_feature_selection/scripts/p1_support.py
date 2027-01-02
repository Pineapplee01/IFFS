"""Describe training support of joint's empirical CMI. Uses frozen P1 arrays only."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd


def ids(q, cols):
    # Relabel after each column to keep the mixed-radix input bounded.
    code = np.zeros(q.shape[1], dtype=np.int64)
    for i in cols:
        code = pd.factorize(code * (int(q[i].max()) + 1) + q[i])[0]
    return code


def empirical_entropy(g, y):
    counts = np.bincount(g)
    _, pairs = np.unique(g * (int(y.max()) + 1) + y, return_counts=True)
    return float((np.sum(counts * np.log2(counts)) - np.sum(pairs * np.log2(pairs))) / len(y))


def support(g, y, all_ids):
    """Potentially informative groups must have variation in both Y and remaining Q."""
    order = np.argsort(g, kind='stable')
    counts = np.bincount(g)
    offsets = np.r_[0, np.cumsum(counts[:-1])]
    def varies(a):
        z = a[order]
        return np.maximum.reduceat(z, offsets) != np.minimum.reduceat(z, offsets)
    mixed = varies(y)
    splittable = mixed & varies(all_ids)
    return dict(n=len(y), groups=len(counts), mixed=int(mixed.sum()),
                mixed_n=int(counts[mixed].sum()), varying=int(splittable.sum()),
                varying_n=int(counts[splittable].sum()),
                mixed_mass=float(counts[mixed].sum()/len(y)),
                varying_mass=float(counts[splittable].sum()/len(y)))


def check_chosen(g, y, column, h_before):
    """Evaluate an existing choice under the original joint condition, without reranking."""
    refined = pd.factorize(g * (int(column.max()) + 1) + column)[0]
    gain = h_before - empirical_entropy(refined, y)
    conditional = empirical_entropy(g, column)
    assert -1e-9 <= gain <= conditional + 1e-9
    return max(0., gain), max(0., conditional)


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def analyze(path, source):
    ds, key, p = path.parts[-3:]
    seed, fold = map(int, key.split('_'))
    with np.load(path.parent/'sampling.npz') as sample:
        tr = sample['dev'][sample['level'] <= int(p)]
    y = np.load(source/ds/'y.npy', mmap_mode='r')[tr].astype(np.int64)
    q = np.load(path/'q.npy', mmap_mode='r')
    names = read(path/'fit.json')['names']
    assert q.shape == (len(names), len(y))
    full = ids(q, range(len(q)))
    h_all = empirical_entropy(full, y)
    rows, memo = [], {}
    for k in (5, 8, 12):
        for branch, rec in read(path/f'picks_{k}.json').items():
            joint, = [r for r in rec['rows'] if r['method'] == 'joint']
            gb, = [r for r in rec['rows'] if r['method'] == 'GB']
            cols = tuple(names.index(f) for f in rec['prefix'])
            if cols not in memo:
                g = ids(q, cols)
                h = empirical_entropy(g, y)
                j_gain, j_cond = check_chosen(g, y, q[names.index(joint['field'])], h)
                gb_gain, gb_cond = check_chosen(g, y, q[names.index(gb['field'])], h)
                assert abs(j_gain - joint['score']) < 1e-9
                assert gb_gain <= j_gain + 1e-9
                memo[cols] = dict(**support(g, y, full), h_joint=h, joint_field=joint['field'],
                                  gb_field=gb['field'], gb_top_gain=gb['score'],
                                  gb_under_joint=gb_gain, gb_cond_entropy=gb_cond, joint_cond_entropy=j_cond)
            info = memo[cols]
            assert (joint['field'],gb['field']) == (info['joint_field'],info['gb_field'])
            assert info['groups'] == joint['parent']['groups']
            assert abs(info['h_joint'] - joint['parent']['h_y']) < 1e-9
            total_gain = info['h_joint'] - h_all
            assert joint['score'] <= total_gain + 1e-9
            if not info['varying']:
                assert abs(total_gain) < 1e-9 and joint['ties'] == len(q) - len(cols)
            rows.append(dict(ds=ds, seed=seed, fold=fold, p=int(p), k=k, branch=branch, **info,
                             h_all=h_all, remaining_cmi=max(0., total_gain),
                             top_gain=joint['score'], zero=joint['score'] <= 1e-10))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    parser.add_argument('--jobs', type=int, default=3)
    args = parser.parse_args()
    root = args.run
    meta = read(root/'done.json')
    source = Path(read(root/'config.json')['source'])
    inputs = [p.parent for p in sorted(root.glob('*/*/*/fit.json'))]
    assert len(inputs) == meta['fits'] == 150
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        batches = pool.map(lambda path: analyze(path, source), inputs)
        out = pd.DataFrame([r for batch in batches for r in batch])
    assert len(out) == meta['picks']*2
    out.to_csv(sys.stdout, index=False)


if __name__ == '__main__':
    main()
