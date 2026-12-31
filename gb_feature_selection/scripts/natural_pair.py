"""Matched-cardinality ranking, scoring and local information decomposition."""
from scripts.natural_cv import BASE,OUT,context,jobs,save
from scripts.safe_rank import encode,score,Grouping,OPTIONS
from gbfs.reporting import assess
from sklearn.ensemble import RandomForestClassifier
import os,sys,ctypes,json,time
import numpy as np
import pandas as pd
from joblib import Parallel,delayed

MODES=('MI','CMIM','V5','geometry')
TARGETS=('GBNRS','SFS','GBDH')

def explain(g,q,y,order,chosen,names,value):
    # Weighted local contributions using the minimizing control in the actual score.
    C=int(y.max()+1)
    def h(code):
        cell=pd.factorize(g*(int(code.max())+1)+code)[0]
        _,ix=np.unique(cell,return_index=True)
        hist=np.bincount(cell*C+y,minlength=len(ix)*C).reshape(-1,C)
        def t(v):return v*np.log2(np.maximum(v,1))
        return np.bincount(g[ix],weights=(t(hist.sum(1))-t(hist).sum(1))/len(g),minlength=g.max()+1)
    v=q[chosen].astype(np.int64)
    options=[]
    for i in order:
        a=q[i].astype(np.int64)
        d=h(a)-h(a*(v.max()+1)+v)
        options.append((float(d.sum()),i,d))
    total,i,contrib=min(options,key=lambda t:t[0])
    assert abs(total-value)<1e-8,(total,value)
    counts=np.bincount(g*C+y,minlength=(int(g.max())+1)*C).reshape(-1,C)
    j=int(contrib.argmax())
    return dict(field=names[chosen],control=names[i],bits=total,groups=len(counts),
                mixed=int(((counts>0).sum(1)>1).sum()),positive=int((contrib>1e-10).sum()),
                top_group=j,top_support=int(counts[j].sum()),class_counts=counts[j].tolist(),
                top_bits=float(contrib[j]),top_share=float(contrib[j]/total) if total>1e-10 else None)


def path(z,q,y,mode,lib,limit,names,resume=None):
    order=[];hist=[];details={}
    vals=np.full(len(q),np.inf)
    total=0
    if resume is not None and mode in ('geometry','V5'):
        order=resume['order']
        hist=resume['history']
        details=resume['details']
        total=hist[-1][3]
    for step in range(len(order),limit):
        start=time.perf_counter()
        g=np.zeros(len(y),dtype=np.int64)
        if not step:vals=score(q,y,g,[None],[],lib)
        elif mode=='CMIM':
            vals=np.minimum(vals,score(q,y,g,[q[order[-1]]],order,lib))
        elif mode in ('V5','geometry'):
            A=z[order].T.copy()
            kind='geometry' if mode=='geometry' else 'purity'
            g=Grouping(kind,OPTIONS,42).fit(A,y).predict(A)
            vals=score(q,y,g,[q[i] for i in order],order,lib)
        vals[order]=-np.inf
        j=int(np.flatnonzero(vals>=vals.max()-1e-10)[0])
        total+=time.perf_counter()-start
        hist.append([j,float(vals[j]),int(g.max()+1),total])
        if mode!='MI' and step+1 in (5,8):
            details[step+1]=explain(g,q,y,order,j,names,vals[j])
        order.append(j)
    return dict(order=order,history=hist,details=details)

def rankings(ds,s,f,mode,limit):
    key,p,sha,tr,te,y,ref,z=context(ds,s,f)
    dest=OUT/f'{ds}_{key}_rank_{mode}.json'
    if dest.exists() and len(json.loads(dest.read_text())['order'])>=limit:return
    raw=np.load(p/'data.npy',mmap_mode='r')
    meta=json.loads((p/'registry.json').read_text())
    enc,q,names,_=encode(raw,tr,meta['names'])
    assert names==ref['names'] and np.array_equal(enc,z)
    del enc
    lib=ctypes.CDLL(str((BASE/'counts.so').resolve()))
    lib.gains.restype=None
    resume=json.loads(dest.read_text()) if dest.exists() else None
    result=path(np.ascontiguousarray(z[:,tr]),q,y[tr],mode,lib,min(limit,len(names)),names,resume)
    result['sha']=sha
    assert result['order'][:12]==ref['ranks'][mode]['order'][:min(limit,12)],(ds,key,mode,result['order'][:12])
    save(dest,result)
    print('ranking',ds,key,mode,len(result['order']),flush=True)


def compare(ds,s,f):
    import fcntl
    with (OUT/f'{ds}_{s}_{f}.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        return compare_locked(ds,s,f)

def compare_locked(ds,s,f):
    if (OUT/f'{ds}_{s}_{f}_matched.json').exists():return
    key,p,sha,tr,te,y,ref,z=context(ds,s,f)
    prefix=f'{ds}_{key}_'
    files={m:OUT/(prefix+m+'.json') for m in TARGETS}
    actual={m:json.loads(v.read_text()) for m,v in files.items()}
    for row in actual.values():
        assert row['sha']==sha and row['names']==ref['names']
    ks=sorted({row['k'] for row in actual.values()})
    cache={}
    rows=[]
    for mode in MODES:
        file=OUT/(prefix+'rank_'+mode+'.json')
        if not file.exists() or len(json.loads(file.read_text())['order'])<max(ks):
            rankings(ds,s,f,mode,max(12,max(ks)))
        info=json.loads(file.read_text())
        assert info['sha']==sha
        for k in ks:
            cols=tuple(sorted(info['order'][:k]))
            assert len(set(cols))==k
            if cols not in cache:
                yt=y[tr];matrix=z[list(cols)].T
                model=RandomForestClassifier(n_estimators=64,class_weight='balanced',random_state=s,n_jobs=1)
                pred=model.fit(matrix[tr],yt).predict(matrix[te])
                rare=1+np.argsort(np.bincount(yt)[1:],kind='stable')[:3]
                cache[cols]=assess(y[te],pred,list(range(y.max()+1)),rare)[0]
            rows.append(dict(method=mode,k=k,seconds=info['history'][k-1][3],
                             fields=[ref['names'][i] for i in cols],**cache[cols]))
    save(OUT/(prefix+'matched.json'),dict(sha=sha,rows=rows))
    print('matched',ds,key,ks,flush=True)


if __name__=='__main__':
    assert OUT!=BASE
    if '--rank' in sys.argv:
        tasks=[delayed(rankings)(ds,s,f,m,36 if ds=='Edge' else 30)
               for m in ('geometry','V5','CMIM','MI') for ds,s,f in jobs()]
    elif '--ready' in sys.argv:
        tasks=[delayed(compare)(d,s,f) for d,s,f in jobs()
               if all((OUT/f'{d}_{s}_{f}_{m}.json').exists() for m in TARGETS)]
    else:tasks=[delayed(compare)(*j) for j in jobs()]
    Parallel(n_jobs=int(os.getenv('IFFS_JOBS','16')),batch_size=1)(tasks)
