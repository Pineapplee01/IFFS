"""Train-only preprocessing and ranking for paired industrial comparisons."""
import json,ctypes,subprocess,os,time
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel,delayed
from gbfs.balls import Grouping
from gbfs.information import global_bins
from scripts.safe_registry import OUT, CATS, SEEDS
from scripts.industrial_cv3 import OPTIONS

def encode(x,tr,names):
    z,q,kept,params=[],[],[],{}
    for name,col in zip(names,x):
        a=col[tr]
        v=a[np.isfinite(a)]
        if not len(v) or v.min()==v.max(): continue
        if name in CATS:
            # Temporary file dictionary IDs only identify tokens; rebuild compact train-only codes.
            counts=np.bincount(v.astype(int))
            known=np.flatnonzero(counts)
            vocab=np.full(max(len(counts),int(np.nanmax(col))+1),-1,dtype=np.int32)
            vocab[known]=np.arange(len(known))
            fill=int(counts.argmax())
            values=vocab[np.where(np.isfinite(col),col,fill).astype(int)]
            code=values[tr]
            scaled=values/(len(known)-1)
            params[name]=dict(kind='categorical',n=len(known),unknown=int((values<0).sum()))
        else:
            lo,hi,med=v.min(),v.max(),np.median(v)
            values=np.where(np.isfinite(col),col,med)
            scaled=(values-lo)/(hi-lo)
            code=global_bins(values[tr,None]).ravel()
            if not np.ptp(code):
                code=(values[tr]>lo).astype(int)
            params[name]=dict(kind='numeric',median=float(med),min=float(lo),max=float(hi))
        assert 0<=code.min() and code.max()<255 and np.isfinite(scaled).all()
        z.append(scaled.astype(np.float32));q.append(code.astype(np.uint8));kept.append(name)
    return np.stack(z),np.stack(q),kept,params


def score(q,y,group,controls,selected,lib):
    n=len(y)
    assert q.flags.c_contiguous and q.dtype==np.uint8 and q.shape[1]==n
    y=np.ascontiguousarray(y,np.int32)
    out=np.full(len(q),np.inf)
    out[selected]=-np.inf
    radix=q.max(1).astype(np.int32)+1
    for code in controls:
        g=group if code is None else group*(int(code.max())+1)+code
        g=np.ascontiguousarray(pd.factorize(g)[0],np.int32)
        assert g.min()>=0 and len(g)==n
        lib.gains(n,len(q),int(y.max()+1),int(g.max()+1),
                  *(ctypes.c_void_p(v.ctypes.data) for v in (g,y,q,radix,out)))
    return out


def rank(z,q,y,mode,limit,lib):
    order=[];trace=[]
    vals=np.full(len(q),np.inf)
    for step in range(limit):
        g=np.zeros(len(y),dtype=np.int64)
        if step and mode in ('V5','geometry'):
            A=z[order].T.copy()
            kind='geometry' if mode=='geometry' else 'purity'
            g=Grouping(kind,OPTIONS,42).fit(A,y).predict(A)
            vals=score(q,y,g,[q[j] for j in order],order,lib)
        elif step==0:
            vals=score(q,y,g,[None],[],lib)
        elif mode=='CMIM':
            vals=np.minimum(vals,score(q,y,g,[q[order[-1]]],order,lib))
        else:
            assert mode=='MI'
        vals[order]=-np.inf
        ties=np.flatnonzero(vals>=vals.max()-1e-10)
        order.append(int(ties[0]))
        trace.append([int(g.max()+1),float(vals.max()),len(ties)])
    return order,trace


def prepare(ds,seed,fold):
    path=OUT/ds
    key=f'{seed}_{fold}'
    target=path/(key+'_ranks.json')
    if target.exists():return
    meta=json.loads((path/'registry.json').read_text())
    x,y,split=[np.load(path/(p+'.npy'),mmap_mode='r') for p in ('data','y',key)]
    lib=ctypes.CDLL(str((OUT/'counts.so').resolve()))
    lib.gains.restype=None
    report={}
    for stage in (['train','refit'] if fold else ['train']):
        tr=np.flatnonzero(split==0 if stage=='train' else split!=2)
        z,q,names,params=encode(x,tr,meta['names'])
        train=np.ascontiguousarray(z[:,tr]);yt=y[tr]
        np.save(path/f'{key}_{stage}',z)
        results={}
        for mode in ['MI','CMIM','V5','geometry']:
            start=time.monotonic()
            order,trace=rank(train,q,yt,mode,12 if stage=='refit' or fold==0 else 5,lib)
            results[mode]=dict(order=order,trace=trace,seconds=time.monotonic()-start)
        report[stage]=dict(names=names,params=params,ranks=results)
        del z,q,train
    target.write_text(json.dumps(report))
    print('ranked',ds,key,flush=True)


def run():
    subprocess.run(['g++','-O3','-shared','-fPIC','scripts/safe_counts.cpp','-o',str(OUT/'counts.so')],check=True)
    Parallel(n_jobs=int(os.getenv('IFFS_RANK_JOBS','12')),batch_size=1)(
        delayed(prepare)(ds,s,f) for s in SEEDS for f in range(4) for ds in ['Edge','X'])

if __name__=='__main__':run()
