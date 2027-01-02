"""Full-cohort split registry. No learned statistics or target columns in group keys."""
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from gbfs.data_io import file_hash
from gbfs.semantic import policy

ROOT = Path('../datasets')
OUT = Path(os.environ.get('IFFS_OUT','runs/holdout'))
SOURCES = {
    'Edge': ('edge.csv',157800,15,'53101fad091af20bee815860962a5016b802ee45d456a141042f6183094c3c1a'),
    'X': ('X-IIoTID dataset.csv',820834,19,'7b9290057ee42e784da3c0d84b781815502c9205c74175c96374e71a5ffd98a0')}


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


def cohort(ds):
    fname,n,C,digest=SOURCES[ds]
    src=ROOT/fname
    assert file_hash(src)==digest
    roles=policy(ds,pd.read_csv(src,nrows=0).columns)
    names=[k for k,v in roles.items() if v=='candidate' and k not in EXCLUDE]
    label='Attack_type' if ds=='Edge' else 'class1'
    d=pd.read_csv(src,dtype=str,keep_default_na=False)
    keep=np.flatnonzero(~d.duplicated())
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
            if ds=='Edge':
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
