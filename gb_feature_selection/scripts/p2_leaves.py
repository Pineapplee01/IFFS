"""Attribute existing P2 scores to terminal leaves. Does not change any partitions or choices."""
import argparse
from collections import Counter
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from gbfs.balls import BallTree, bic_improvement
from scripts.p1_curve import read, sha
from scripts.p1_support import ids
from scripts.p2_audit import audit_encoding
from scripts.p2_crossfit import TOL


def reasons(tree, a, labels, g):
    """Read the tree and replay only the proposal that made a leaf stop."""
    n=tree.n_leaves
    depths=np.zeros(n,int)
    todo=[(0,0)]
    while todo:
        pos,depth=todo.pop()
        v=tree.nodes[pos]
        if isinstance(v,int):
            depths[v]=depth
        else:
            todo.extend([(v[2],depth+1),(v[3],depth+1)])
    counts=np.bincount(g,minlength=n)
    groups=np.split(np.argsort(g,kind='stable'),np.cumsum(counts)[:-1])
    result=[]
    for depth,idx in zip(depths,groups):
        proposal=None
        if len(idx)<2*tree.min_leaf:
            reason='size'
        elif depth>=tree.max_depth:
            reason='depth'
        else:
            x=a[idx]
            side=tree.partition(x,*tree._centres(x)).astype(bool)
            proposal=min(int(side.sum()),len(idx)-int(side.sum()))
            if proposal<tree.min_leaf:
                reason='no_split'
            else:
                assert bic_improvement(labels[idx],side)<=0.
                reason='bic'
        result.append((reason,int(depth),proposal))
    assert Counter(z[0] for z in result)==Counter(tree.stops)
    return result


def bits_by_leaf(g,group,y,nleaves):
    """Weighted per-leaf H(Y|group) where the group refines the leaf."""
    dense, unique = pd.factorize(group)
    parent=np.empty(len(unique),dtype=np.int64)
    parent[dense]=g
    assert np.array_equal(parent[dense],g)
    c=int(y.max())+1
    counts=np.bincount(dense*c+y,minlength=c*len(unique)).reshape(-1,c)
    idx,cl=np.nonzero(counts)
    observed=counts[idx,cl].astype(float)
    mass=observed*np.log2(counts.sum(1)[idx]/observed)/len(y)
    return np.bincount(parent[idx],weights=mass,minlength=nleaves)


def decompose(g,y,q,ix,control,best,alternative,leaves):
    def extra(group,j):
        v=q[j]
        return group*(int(v.max())+1)+v
    def h(condition):
        return bits_by_leaf(g,condition,y,leaves)
    base=h(g)
    exact=h(ids(q,ix))
    restored=extra(g,control)
    after=h(restored)
    return dict(n=np.bincount(g,minlength=leaves),h=base,lost=base-exact,
                control_gain=base-after,gb_gain=base-h(extra(g,best)),
                alt_gain=base-h(extra(g,alternative)),
                gb_after=after-h(extra(restored,best)),
                alt_after=after-h(extra(restored,alternative)))


def direction(root,cfg,row):
    ds,seed,fold,p,side=(row[k] for k in ('ds','seed','fold','p','side'))
    dest=root/ds/f'{seed}_{fold}'
    record=dest/str(p)/(side+'.json')
    assert sha(record)==row['record_sha256']
    case=read(record)['cases']['8']
    src=Path(cfg['source'])/ds
    raw_names=read(src/'registry.json')['names']
    with np.load(dest/'halves.npz') as h:
        a=h['half'] if side=='A' else ~h['half']
        use=h['level']<=p
        tr,va=h['dev'][use&a],h['dev'][use&~a]
    y=np.load(src/'y.npy',mmap_mode='r')
    names,q,signed=audit_encoding(np.load(src/'data.npy',mmap_mode='r'),raw_names,tr,va)
    qv=np.ascontiguousarray(signed+1,dtype=np.uint8)
    ix=[names.index(f) for f in case['prefix']]
    best=case['methods']['GB']['selected']
    alt=case['methods']['joint']['selected']
    fit=row['fit'][best]
    low=min(fit[f] for f in case['prefix'])
    control=next(f for f in case['prefix'] if fit[f]<=low+TOL)
    scale=np.maximum(1,q[ix].max(1)).astype(float)
    x=np.ascontiguousarray(q[ix].T,dtype=float)/scale
    v=np.ascontiguousarray(signed[ix].T,dtype=float)/scale
    tree=BallTree(**cfg['options']).fit(x,y[tr])
    assert tree.stops==case['stops']
    g=tree.predict(x)
    stopped=reasons(tree,x,y[tr],g)
    columns={}
    for stage,groups,labels,mat in [('fit',g,y[tr],q),('frozen',tree.predict(v),y[va],qv)]:
        values=decompose(groups,labels,mat,ix,names.index(control),names.index(best),names.index(alt),tree.n_leaves)
        expected = dict(gb_gain=row[stage][best]['GB'],alt_gain=row[stage][alt]['GB'],
                        gb_after=row[stage][best][control],alt_after=row[stage][alt][control],
                        h=case['methods']['GB'][stage]['profile']['h_y'])
        expected['lost']=expected['h']-case['methods']['joint'][stage]['profile']['h_y']
        for key,value in expected.items():
            assert abs(values[key].sum()-value)<1e-8 and np.min(values[key])>=-1e-9
        values['mass']=values['n']/len(labels)
        columns.update({stage+'_'+name:vec for name,vec in values.items()})
    return [dict(ds=ds,seed=seed,fold=fold,p=p,side=side,leaf=i,reason=reason,depth=depth,
            proposed_min=proposal,gb_field=best,joint_field=alt,control=control,
            **{name:v[i] for name,v in columns.items()}) for i,(reason,depth,proposal) in enumerate(stopped)]


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('run',type=Path)
    ap.add_argument('--jobs',type=int,default=12)
    args=ap.parse_args()
    cfg=read(args.run/'config.json')
    audit=read(args.run/'audit.json')['rows']
    assert len(audit)==read(args.run/'done.json')['directions']
    blocks=Parallel(n_jobs=args.jobs,batch_size=1)(delayed(direction)(args.run,cfg,r) for r in audit)
    pd.DataFrame([line for block in blocks for line in block]).to_csv(sys.stdout,index=False)
