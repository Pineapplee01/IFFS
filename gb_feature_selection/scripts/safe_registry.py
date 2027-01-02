"""Full-cohort split registry. No learned statistics or target columns in group keys."""
import json, os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scripts.full_data import SOURCES, ROOT, OUT, file_hash
from gbfs.semantic import policy

SEEDS = (42,123,2024,3407,7777)
CATS = set('Protocol Service http.request.method http.referer http.request.version dns.qry.name.len mqtt.conack.flags mqtt.protoname mqtt.topic'.split())
EXCLUDE = {'Date','Timestamp','Scr_IP','Des_IP'}


def union(a,b):
    offset = int(a.max())+1
    n = offset+int(b.max())+1
    graph = coo_matrix((np.ones(len(a),dtype='int8'),(a,b+offset)),shape=(n,n))
    return connected_components(graph,directed=False)[1][a]


def allocate(y, g, fractions, rng, trials=96):
    """Search whole-group random allocations by class and overall size imbalance only."""
    ids, inverse = np.unique(g,return_inverse=True)
    inverse=inverse.ravel()
    Y=int(y.max()+1)
    joint,cnt=np.unique(inverse*Y+y,return_counts=True)
    ix,cl=divmod(joint,Y)
    target=np.asarray(fractions)[:,None]
    total=np.bincount(y)
    best=np.inf
    win=None
    for _ in range(trials):
        assignment=np.searchsorted(np.cumsum(fractions),rng.random(len(ids))).astype(np.int8)
        count=np.bincount(assignment[ix]*Y+cl,weights=cnt,minlength=len(fractions)*Y).reshape(-1,Y)
        if count.min()<1: continue
        error=np.mean(((count/total-target)/target)**2)+4*np.mean(((count.sum(1)/len(y)-target.ravel())/target.ravel())**2)
        if error<best:
            best=error
            win=assignment
    if win is None:
        if trials<1000: return allocate(y,g,fractions,rng,2048)
        raise ValueError('no class-complete group allocation')
    return win[inverse]


def canonical_tokens(s):
    """Collapse integer-valued decimal literals, preserving protocol strings and hex flags."""
    return s.str.replace(r'^([+-]?\d+)\.0+$',r'\1',regex=True)


def cohort(ds, deduplicate=False, canonical=False):
    fname,n,C,digest=SOURCES[ds]
    src=ROOT/fname
    assert file_hash(src)==digest
    roles=policy(ds,pd.read_csv(src,nrows=0).columns)
    names=[k for k,v in roles.items() if v=='candidate' and k not in EXCLUDE]
    label='Attack_type' if ds=='Edge' else 'class1'
    d=pd.read_csv(src,dtype=str,keep_default_na=False,
                  usecols=None if deduplicate else names+[label])
    keep=np.flatnonzero(~d.duplicated()) if deduplicate else np.arange(n)
    target=d.pop(label).str.strip()
    d=d[names]
    root=Path('runs/full3')/ds
    card=json.loads((root/'card.json').read_text())
    old,y=[np.load(root/(k+'.npy')) for k in ('g','y')]
    assert len(d)==n and len(names)==(61 if ds=='X' else 46)
    assert card['sha256']==digest and np.array_equal(pd.Categorical(target,categories=card['labels']).codes,y)
    raw=pd.factorize(pd.util.hash_pandas_object(d,index=False))[0]
    for j,col in enumerate(names):
        s=d[col].str.strip()
        if col in CATS:
            if canonical and ds=='Edge':
                s=canonical_tokens(s)
            s=s.replace({'':None,'?':None,'-':None})
            codes,vocab=pd.factorize(s,sort=True)
            x=codes.astype(float)
            x[x<0]=np.nan
        else:
            if ds=='X':
                s=s.replace({'True':'1','False':'0','TRUE':'1','FALSE':'0','excel':None,'aza':None,'#DIV/0!':None})
            x=pd.to_numeric(s,errors='coerce').to_numpy(float,copy=True)
            x[~np.isfinite(x)]=np.nan
            if not np.isfinite(x).any(): raise ValueError(col)
        d[col]=x
    h=pd.factorize(pd.util.hash_pandas_object(d,index=False))[0]
    g=union(union(old,raw),h)
    return names,card['labels'],d.to_numpy(float).T.copy(),y,g,old,raw,h,keep


def make(ds):
    _,n,C,digest=SOURCES[ds]
    names,labels,data,y,g,old,raw,h,_=cohort(ds)
    path=OUT/ds
    path.mkdir()
    for key,arr in [('data',data),('y',y),('groups',g)]:
        np.save(path/key,arr)
    meta=dict(names=names,labels=labels,sha256=digest,n=n,groups=len(np.unique(g)),
              min_class_groups=int(pd.Series(g).groupby(y).nunique().min()),splits={})
    for seed in SEEDS:
        rng=np.random.default_rng(seed)
        outer=allocate(y,g,[1/3]*3,rng)
        for fold in range(4):
            if fold==0:
                split=allocate(y,g,[.70,.10,.20],rng)
            else:
                dev=outer!=fold-1
                split=np.full(n,2,dtype=np.int8)
                split[dev]=allocate(y[dev],g[dev],[.85,.15],rng)
            tab=np.bincount(split*C+y,minlength=3*C).reshape(3,C)
            assert tab.min()>0 and tab.sum()==n
            # Every source group maps to a single partition.
            for gid in (old,raw,h,g):
                mapping=np.empty(gid.max()+1,dtype=np.int8)
                mapping[gid]=split
                assert np.array_equal(mapping[gid],split)
            key=f'{seed}_{fold}'
            meta['splits'][key]=dict(counts=tab.tolist(),sizes=tab.sum(1).tolist())
            np.save(path/key,split)
        print(ds,seed,'registered',flush=True)
    (path/'registry.json').write_text(json.dumps(meta,indent=2))


if __name__=='__main__':
    from joblib import Parallel, delayed
    Parallel(n_jobs=2)(delayed(make)(ds) for ds in SOURCES)
