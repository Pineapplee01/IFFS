"""In-memory fallback for the locked registry. No row data or caches written."""
from pathlib import Path
import io,hashlib,json
import pandas as pd
import numpy as np
from gbfs.holdout.cohort import SOURCES,CATS,canonical_tokens,union,allocate,SEEDS,file_hash
from gbfs.holdout.registry import check_partition
from scripts.xiiotid_smoke import COLS,numeric_fields

def digest(a):
    buf=io.BytesIO()
    np.save(buf,a)
    return hashlib.sha256(buf.getbuffer()).hexdigest()

def load(d):
    meta=json.loads(Path('verified/holdout_20270101_212325',d+'.json').read_text())
    f=Path('../datasets',SOURCES[d][0]) if d=='X' else next(Path('../datasets').rglob('ML-EdgeIIoT-dataset.csv'))
    assert file_hash(f)==meta['source']==SOURCES[d][3]
    if d=='X':
        prev=pd.read_csv(f,usecols=list(COLS),dtype=str)
        numeric_fields(prev)
        old=pd.factorize(pd.util.hash_pandas_object(prev[list(COLS)],index=False),sort=True)[0]
        del prev
    frame=pd.read_csv(f,dtype=str,keep_default_na=False)
    if d=='Edge':
        a=frame['ip.src_host']+':'+frame['tcp.srcport']
        b=frame['ip.dst_host']+':'+frame['tcp.dstport']
        old=pd.factorize(np.where(a<=b,a+'|'+b,b+'|'+a),sort=True)[0]
    keep=np.flatnonzero(~frame.duplicated())
    assert len(frame)==meta['raw'] and len(keep)==meta['kept']
    y=pd.Categorical(frame['Attack_type' if d=='Edge' else 'class1'].str.strip(),categories=meta['labels']).codes.astype('int64')
    frame=frame[meta['names']]
    raw=pd.factorize(pd.util.hash_pandas_object(frame,index=False))[0]
    for name in meta['names']:
        s=frame[name].str.strip()
        if name in CATS:
            if d=='Edge':s=canonical_tokens(s)
            x=pd.factorize(s.replace({'':None,'?':None,'-':None}),sort=True)[0].astype(float)
            x[x<0]=np.nan
        else:
            if d=='X':s=s.replace({'True':'1','False':'0','TRUE':'1','FALSE':'0','excel':None,'aza':None,'#DIV/0!':None})
            x=pd.to_numeric(s,errors='coerce').to_numpy(float,copy=True)
            x[~np.isfinite(x)]=np.nan
        frame[name]=x
    canon=pd.factorize(pd.util.hash_pandas_object(frame,index=False))[0]
    g=union(union(old,raw),canon)
    data=frame.to_numpy(float).T.copy()[:,keep].copy(order='C')
    del frame
    y=y[keep]
    groups=g[keep]
    for name,arr in dict(y=y,source_rows=keep,groups=groups,data=data).items():
        h=digest(arr)
        print(d,name,arr.dtype,h==meta['arrays'][name],flush=True)
        assert h==meta['arrays'][name],(name,h)
    splits={}
    for seed in SEEDS:
        z=allocate(y,groups,[.7,.1,.2],np.random.default_rng(seed))
        expected=meta['splits'][str(seed)]
        assert check_partition(y,z,[old[keep],raw[keep],canon[keep],groups]).tolist()==expected['counts']
        assert digest(z)==expected['sha256']
        splits[seed]=z
    print(d,'five splits verified',flush=True)
    return meta,data,y,groups,splits
if __name__=='__main__':
    import sys
    for d in sys.argv[1:]:load(d)
