"""Paired geometry ablation at k=5. Only the training geometry changes."""
import json
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from gbfs.semantic import blocks
from scripts.semantic_cv import cohort, rank, SOURCES, SEED, OUT


def compare(ds):
    frame, _, _, idx, g, y, labels = cohort(ds, False)
    for i in [1, 2, 3]:
        tr, te = np.flatnonzero(idx != i), np.flatnonzero(idx == i)
        if np.intersect1d(g[tr], g[te]).size or any(len(np.unique(y[k])) != len(labels) for k in (tr, te)):
            raise ValueError('Invalid fold')
        data = blocks(frame, tr, te)
        ordinal = {n: (q[:, None]/max(1,int(q.max())), b, q) for n, (a,b,q) in data.items()}
        cache = {}
        for name, m in [('dual', data), ('ordinal', ordinal)]:
            order, trace = rank(m, y[tr], 'V5', SEED+i, 5)
            key = tuple(sorted(order))
            if key not in cache:
                rf = RandomForestClassifier(n_estimators=64, class_weight='balanced', random_state=SEED+i, n_jobs=1)
                rf.fit(np.column_stack([data[j][0] for j in key]), y[tr])
                pred = rf.predict(np.column_stack([data[j][1] for j in key]))
                cache[key] = float(f1_score(y[te], pred, average='macro'))
            yield dict(dataset=ds, fold=i, geometry=name, fields=order, trace=trace, macro_f1=cache[key])
        del data, ordinal, m


if __name__ == '__main__':
    with (OUT/'geometry_pairs.jsonl').open('x') as f:
        for dataset in SOURCES:
            for row in compare(dataset):
                print(json.dumps(row), file=f, flush=True)
                print(row, flush=True)
