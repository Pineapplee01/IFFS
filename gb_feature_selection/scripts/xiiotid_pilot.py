"""19-class exploratory sample, disjoint observed vectors, NOT sessions."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.xiiotid_smoke import COLS, numeric_fields
from data_io import prepare, file_hash


def assign_groups(frame, seed):
    # Place large groups first. Minimize incremental class-normalized squared
    # deviations from the 60/20/20 targets. Never inspect classifier outcomes.
    counts = pd.crosstab(frame.vector_group, frame.class1)
    values = counts.to_numpy(dtype=float)
    totals = values.sum(axis=0)
    deficit = np.outer([.6, .2, .2], totals)
    rng = np.random.default_rng(seed)
    order = np.lexsort((rng.random(len(values)), -values.sum(axis=1)))
    roles = np.empty(len(values), dtype='<U5')
    for i in order:
        j = np.argmax((deficit / totals**2) @ values[i])
        deficit[j] -= values[i]
        roles[i] = ('train', 'val', 'test')[j]
    split = frame.vector_group.map(dict(zip(counts.index, roles)))
    if (pd.crosstab(split, frame.class1) == 0).any().any() or split.nunique() != 3:
        raise ValueError('Insufficient class coverage across groups')
    return split


def build(src, out, cap=1200, seed=20261214):
    if out.exists():
        raise FileExistsError(out)
    frame = pd.read_csv(src, usecols=[*COLS, 'class1'], dtype=str)
    frame['class1'] = frame.class1.str.strip()
    if frame.class1.nunique() != 19 or frame.class1.isna().any():
        raise ValueError('Expected 19 classes without missing labels')
    rng = np.random.default_rng(seed)
    rows = np.concatenate([rng.choice(ix, min(cap, len(ix)), replace=False)
                           for ix in frame.groupby('class1').indices.values()])
    data = frame.iloc[np.sort(rows)].copy()
    data['source_row'] = data.index
    numeric_fields(data)
    data['vector_group'] = pd.util.hash_pandas_object(data[list(COLS)], index=False).map('{:016x}'.format)
    split = assign_groups(data, seed)
    out.mkdir(parents=True)
    data.to_csv(out/'sample.csv', index=False)
    pd.DataFrame({'row_id': data.index, 'split': split}).to_csv(out/'roles.csv', index=False)
    m = prepare(out/'sample.csv', out/'bundle', 'class1', 'Normal', list(COLS),
                id_col='source_row', group_col='vector_group', split_path=out/'roles.csv', seed=seed)
    recipe = dict(source_sha256=file_hash(src), seed=seed, cap=cap, rows=len(data),
                  groups=data.vector_group.nunique(), grouping='observed vectors only, not sessions',
                  counts=m['offline_class_counts'], fields=m['feature_names'],
                  overlap=m['encoded_vector_match_train_fraction'])
    (out/'recipe.json').write_text(json.dumps(recipe, indent=2), encoding='utf8')
    print(recipe)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('src', type=Path)
    p.add_argument('out', type=Path)
    args = p.parse_args()
    build(args.src, args.out)
