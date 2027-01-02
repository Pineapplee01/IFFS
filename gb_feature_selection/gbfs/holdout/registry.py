"""Fresh repeated holdouts from the original rows. Never read legacy fold assignments."""
import json
import os
import numpy as np
from .cohort import cohort, allocate, OUT, SOURCES, SEEDS, file_hash


def check_partition(y, split, keys):
    c = int(y.max()) + 1
    tab = np.bincount(split.astype(int)*c + y, minlength=3*c).reshape(3,c)
    if tab.min() < 1 or tab.sum() != len(y):
        raise ValueError("missing class or row")
    for key in keys:
        owner = np.empty(int(key.max())+1, dtype=np.int8)
        owner[key] = split
        if not np.array_equal(owner[key], split):
            raise ValueError("group leakage")
    return tab


def datasets():
    selected = os.environ.get('IFFS_HOLDOUT_DATASET')
    if selected is None:
        return list(SOURCES)
    if selected not in SOURCES:
        raise ValueError(selected)
    return [selected]


def register(ds):
    names, labels, x, y, g, old, raw, h, keep = cohort(ds)
    path = OUT/ds
    path.mkdir()
    assert labels[0] == 'Normal' and len(np.unique(y[keep])) == len(labels)
    keys = [a[keep] for a in (old,raw,h,g)]
    y = y[keep].astype(np.int64)
    np.save(path/'source_rows',keep)
    np.save(path/'data',x[:,keep].copy(order='C'))
    np.save(path/'y',y)
    np.save(path/'groups',keys[-1])
    lo = np.full(h.max()+1,len(labels))
    hi = np.full_like(lo,-1)
    np.minimum.at(lo,keys[2],y)
    np.maximum.at(hi,keys[2],y)
    info = dict(names=names,labels=labels,source=SOURCES[ds][3],raw=len(g),
                categorical_policy='integer_decimal_v1' if ds=='Edge' else 'original',
                kept=len(y),duplicates=len(g)-len(y),groups=len(np.unique(keys[-1])),
                conflict_rows=int((lo<hi)[keys[2]].sum()),splits={})
    for seed in SEEDS:
        split = allocate(y,keys[-1],[.70,.10,.20],np.random.default_rng(seed))
        tab = check_partition(y,split,keys)
        file = path/f'{seed}.npy'
        np.save(file,split)
        info['splits'][seed] = dict(counts=tab.tolist(),sizes=tab.sum(1).tolist(),
                                   sha256=file_hash(file),cross_group_overlap=0)
        print(ds,seed,len(y),tab.sum(1),flush=True)
    files = ['source_rows','data','y','groups']
    info['arrays'] = {k:file_hash(path/(k+'.npy')) for k in files}
    (path/'registry.json').write_text(json.dumps(info,indent=2))


def cli():
    for ds in datasets():
        register(ds)


if __name__ == "__main__":
    cli()
