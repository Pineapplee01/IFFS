"""Rebuild a frozen outer fold in memory. Reject any source or split mismatch."""
import io,hashlib,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.safe_registry import union,allocate,CATS,ROOT,SOURCES,file_hash
from scripts.safe_rank import encode
from scripts.xiiotid_smoke import numeric_fields,COLS
PREV=Path('verified/safe_full')

def load(ds):
    meta=json.loads((PREV/'checks.json').read_text())[ds]
    names=meta['columns']
    f=ROOT/SOURCES[ds][0]
    if not f.exists() and ds=='Edge': f=next(ROOT.rglob('ML-EdgeIIoT-dataset.csv'))
    assert file_hash(f)==meta['sha256']
    target='class1' if ds=='X' else 'Attack_type'
    d=pd.read_csv(f,usecols=names+[target],dtype=str,keep_default_na=False)
    t=d.pop(target).str.strip()
    y=pd.Categorical(t,categories=['Normal']+sorted(set(t)-{'Normal'})).codes.astype('int64')
    if ds=='X':
        raw=pd.read_csv(f,usecols=list(COLS),dtype=str)
        numeric_fields(raw)
        keys=pd.util.hash_pandas_object(raw[list(COLS)],index=False).to_numpy()
    else:
        raw=pd.read_csv(f,usecols=['ip.src_host','ip.dst_host','tcp.srcport','tcp.dstport'],dtype=str,keep_default_na=False)
        a,b=[raw['ip.'+v+'_host']+':'+raw['tcp.'+v+'port'] for v in ('src','dst')]
        keys=np.where(a<=b,a+'|'+b,b+'|'+a)
    old=pd.factorize(keys,sort=True)[0]
    del raw,keys
    h=pd.factorize(pd.util.hash_pandas_object(d,index=False))[0]
    for col in names:
        v=d[col].str.strip()
        if col in CATS:
            x=pd.factorize(v.replace({'':None,'?':None,'-':None}),sort=True)[0].astype(float)
            x[x<0]=np.nan
        else:
            if ds=='X': v=v.replace({'True':'1','False':'0','TRUE':'1','FALSE':'0','excel':None,'aza':None,'#DIV/0!':None})
            x=pd.to_numeric(v,errors='coerce').to_numpy(float,copy=True)
            x[~np.isfinite(x)]=np.nan
        d[col]=x
    g=union(union(old,h),pd.factorize(pd.util.hash_pandas_object(d,index=False))[0])
    assert len(np.unique(g))==meta['groups']
    return d.to_numpy(float).T.copy(),names,y,g

def folds(ds,y,g,seed):
    rng=np.random.default_rng(seed)
    outer=allocate(y,g,[1/3]*3,rng)
    allocate(y,g,[.7,.1,.2],rng)
    table=pd.read_csv(PREV/'splits.csv')
    out=[]
    for i in range(3):
        dev=outer!=i
        split=np.full(len(y),2,dtype=np.int8)
        split[dev]=allocate(y[dev],g[dev],[.85,.15],rng)
        buf=io.BytesIO(); np.save(buf,split)
        digest=hashlib.sha256(buf.getvalue()).hexdigest()
        assert digest==table[(table.ds==ds)&(table.seed==seed)&(table.fold==i+1)].sha256.iloc[0],digest
        print('verified',ds,i+1,digest,flush=True)
        out.append((np.flatnonzero(dev),np.flatnonzero(~dev),digest))
    return out

if __name__=='__main__':
    for ds in ('Edge','X'):
        x,names,y,g=load(ds)
        folds(ds,y,g,42)
        del x
