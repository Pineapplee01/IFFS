"""Held-out conditional predictive gain for the field selected by the fixed-prefix GB."""
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from gbfs.information import global_bins
from scripts.group_swap import SRC, DEST, tree, joint_ids
from scripts.safe_registry import CATS


def codes(x, name, tr):
    train = x[tr]
    valid = train[np.isfinite(train)]
    if name in CATS:
        counts = np.bincount(valid.astype(int))
        known = np.flatnonzero(counts)
        values = np.where(np.isfinite(x), x, counts.argmax()).astype(int)
        lookup = np.full(max(values.max(),known.max())+1,-1,dtype=np.int64)
        lookup[known] = np.arange(len(known))
        return lookup[values]
    values = np.where(np.isfinite(x), x, np.median(valid))
    q, edges = global_bins(values[tr,None],return_cuts=True)
    if not np.ptp(q):
        return (values>valid.min()).astype(np.int64)
    return np.searchsorted(edges[0],values)


def check(g, code, y, tr, te, labels, want_case):
    c = len(labels)
    def counts(ids):
        return np.bincount(ids[tr]*c+y[tr],minlength=(int(ids.max())+1)*c).reshape(-1,c)
    parent = counts(g)
    v = pd.factorize(g*(code.max()+2)+code+1)[0]
    child = counts(v)
    p, q = parent.sum(1), child.sum(1)
    before = (parent[g[te],y[te]]+1)/(p[g[te]]+c)
    unseen = p[g[te]]==0
    before[unseen] = ((parent.sum(0)+1)/(len(tr)+c))[y[te][unseen]]
    after = (child[v[te],y[te]]+10*before)/(q[v[te]]+10)
    gain = np.log2(after/before)
    result = dict(gain_bits=float(gain.mean()),unseen=float(unseen.mean()),
                  unseen_child=float((q[v[te]]==0).mean()))
    if want_case:
        # Per-row empirical log ratio summed by training ball equals its weighted CMI.
        b, d, t = g[tr], v[tr], y[tr]
        ratio = np.log2((child[d,t]/q[d])/(parent[b,t]/p[b]))
        contrib = np.bincount(b,weights=ratio)/len(tr)
        top = int(contrib.argmax())
        test = g[te]==top
        ids = np.argsort(-parent[top],kind='stable')[:2]
        result.update(groups=int((p>0).sum()),train_score=float(contrib.sum()),top=top,
                      top_bits=float(contrib[top]),top_train=int(p[top]),top_test=int(test.sum()),
                      top_gain=float(gain[test].mean()) if test.any() else None,
                      first=labels[ids[0]],second=labels[ids[1]],
                      first_n=int(parent[top,ids[0]]),second_n=int(parent[top,ids[1]]))
    return result


def audit(path):
    r, = [v for v in json.loads(path.read_text()) if v['k']==5 and v['method']=='GB']
    root = SRC/r['ds']
    meta = json.loads((root/'registry.json').read_text())
    split = np.load(root/f"{r['seed']}_{r['fold']}.npy")
    tr,te = np.flatnonzero(split!=2),np.flatnonzero(split==2)
    x = np.load(root/'data.npy',mmap_mode='r')
    y = np.load(root/'y.npy').astype(np.int64)
    names = r['prefix'].split('|')+[r['field']]
    mat = np.stack([codes(x[meta['names'].index(name)],name,tr) for name in names])
    a = mat[:-1].T/np.maximum(1,mat[:-1, tr].max(1))
    t,_ = tree('bic',np.ascontiguousarray(a[tr]),y[tr])
    g = t.predict(np.ascontiguousarray(a))
    j = joint_ids(mat[:-1]+1,range(4))
    gb = check(g,mat[-1],y,tr,te,meta['labels'],True)
    assert gb['groups']==r['groups'] and abs(gb['train_score']-r['train_score'])<1e-8
    joint = check(j,mat[-1],y,tr,te,meta['labels'],False)
    return dict(ds=r['ds'],seed=r['seed'],fold=r['fold'],field=r['field'],prefix=r['prefix'],
                **gb,**{'joint_'+key:value for key,value in joint.items()})


if __name__=='__main__':
    files = sorted(Path(os.environ['COMPLEMENT_SRC']).glob('*.json'))
    assert len(files)==30
    table = pd.DataFrame(Parallel(n_jobs=8)(delayed(audit)(f) for f in files))
    table.to_csv(DEST/'local.csv',index=False)
    print(table.groupby('ds')[['gain_bits','joint_gain_bits']].mean())
