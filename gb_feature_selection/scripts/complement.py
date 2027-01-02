"""Fixed CMIM prefix, train-only partitions and held-out incremental prediction."""
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.cluster import KMeans
from sklearn.tree import DecisionTreeClassifier
from scripts.group_swap import SRC, DEST, load, lib, tree, joint_ids
from scripts.safe_registry import SEEDS
from scripts.safe_rank import score
from scripts.safe_eval import classify
from gbfs.information import conditional_entropy
from gbfs.reporting import assess

BUDGETS = (5, 2, 3, 8, 12)
SWAP = Path('runs/swap_20261231_224341')


def probe(z, y, tr, te, cols, labels, seed):
    # The same learner and test set score every candidate, including the prefix.
    x = z[cols].T.copy()
    clf = DecisionTreeClassifier(criterion='entropy', min_samples_leaf=32, random_state=seed)
    clf.fit(x[tr], y[tr])
    leaves = clf.apply(x)
    c = len(labels)
    hist = np.bincount(leaves[tr]*c + y[tr], minlength=clf.tree_.node_count*c).reshape(-1,c)
    test = hist[leaves[te]]
    prob = (test[np.arange(len(te)), y[te]] + 1) / (test.sum(1) + c)
    pred = test.argmax(1)
    rare = 1 + np.argsort(np.bincount(y[tr])[1:], kind='stable')[:3]
    metrics, _, _ = assess(y[te], pred, labels, rare)
    return dict(**metrics, loss_bits=float(-np.log2(prob).mean()))


def job(ds, seed, fold):
    key = f'{seed}_{fold}'
    root = SRC / ds
    labels = json.loads((root/'registry.json').read_text())['labels']
    split = np.load(root/f'{key}.npy')
    full_y = np.load(root/'y.npy').astype(np.int64)
    tr, te = np.flatnonzero(split != 2), np.flatnonzero(split == 2)
    assert len(tr)+len(te)=={'X':820834,'Edge':157800}[ds]
    z,q,y,names,_,frozen = load(ds,key)
    full_z = np.load(root/f'{key}_refit.npy', mmap_mode='r')
    assert np.array_equal(full_z[:,tr], z) and np.array_equal(y, full_y[tr])
    h = lib()
    cmim = frozen['ranks']['CMIM']['order']
    mi = frozen['ranks']['MI']['order']
    records = []
    for k in BUDGETS:
        prefix = cmim[:k-1]
        rows = []
        def add(method, col, **stats):
            assert col not in prefix
            cols = sorted(prefix + ([] if col is None else [col]))
            rows.append(dict(ds=ds,seed=seed,fold=fold,k=k,method=method,cols=cols,
                             prefix='|'.join(names[i] for i in prefix),
                             field=names[col] if col is not None else '', **stats))
        add('prefix',None)
        add('CMIM',cmim[k-1])
        add('MI',next(i for i in mi if i not in prefix))
        joint = joint_ids(q,prefix)
        a = np.ascontiguousarray(q[prefix].T,dtype=np.float64)
        a /= np.maximum(1,a.max(0))
        t,g = tree('bic',a,y)
        m = t.n_leaves
        assert len(pd.unique(joint*m+g)) == len(pd.unique(joint))
        def select(method, groups, control=False):
            groups = np.asarray(groups, dtype=np.int64)
            n = np.bincount(groups)
            n = n[n>0]
            controls = [q[i] for i in prefix] if control else [None]
            vals = score(q,y,groups,controls,prefix,h)
            j = int(np.flatnonzero(vals >= vals.max()-1e-10)[0])
            add(method,j,groups=len(n),singletons=int((n==1).sum()),
                small_mass=float(n[n<5].sum()/len(y)),median_size=float(np.median(n)),
                h_y_group=conditional_entropy(y,groups,len(labels)),train_score=float(vals[j]),
                ties=int((vals>=vals.max()-1e-10).sum()))
        select('joint',joint)
        select('GB',g)
        select('GB_min',g,True)
        select('GB_raw',tree('bic',np.ascontiguousarray(z[prefix].T),y)[1])
        if k==5:
            if m>1:
                km = KMeans(n_clusters=m,n_init=3,random_state=seed).fit_predict(a)
                dt = DecisionTreeClassifier(criterion='entropy',max_leaf_nodes=m,
                        min_samples_leaf=32,random_state=seed).fit(a,y).apply(a)
            else:
                km = dt = g
            select('KM',pd.factorize(km)[0])
            select('Tree',pd.factorize(dt)[0])
        # Finish all choices for this budget before opening its held-out outcomes.
        cache = {}
        for r in rows:
            cols = r['cols']
            tag = '-'.join(map(str,cols))
            if tag not in cache:
                cache[tag] = {'probe':probe(full_z,full_y,tr,te,cols,labels,seed)}
                if k==5:
                    prior = SWAP/ds/'eval'/f'{key}_{tag}.json'
                    if prior.exists():
                        v = json.loads(prior.read_text())
                        assert v['cols']==cols and v['labels']==labels
                    else:
                        v = classify(root,key,'refit',cols,tr,te,full_y,labels,'RF')
                    cache[tag]['RF'] = dict(macro_f1=v['macro_f1'], normal_far=v['normal_far'],
                        rare_attack_macro_recall=v['rare_attack_macro_recall'],
                        loss_bits=v['loss']/np.log(2), recall=dict(zip(labels,v['recall'])),
                        reused=prior.exists())
            records.append(dict(**r,**cache[tag]))
        print(ds,key,k,len(cache),m,flush=True)
    (DEST/f'{ds}_{key}.json').write_text(json.dumps(records,allow_nan=False))


if __name__ == '__main__':
    lib()
    Parallel(n_jobs=int(os.getenv('COMPLEMENT_JOBS','18')),batch_size=1)(
        delayed(job)(ds,s,f) for s in SEEDS for f in (1,2,3) for ds in ('Edge','X'))
    print('complete',flush=True)
