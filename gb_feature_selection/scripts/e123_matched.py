"""Sensitivity check. Exchange only unequal values in each arm, with equal actual changes."""
from pathlib import Path
import sys,json
from scripts.e123_regions import context,save,run,P1,OUT,OPTIONS,BallTree,metrics,matrix,RandomForestClassifier,np
SRC=Path(sys.argv[1])

def pairs(ix,x,rng):
    ix=rng.permutation(ix)
    ix=ix[np.argsort(x[ix],kind='stable')]
    n=len(ix)//2
    a,b=ix[:n],ix[len(ix)-n:]
    take=np.flatnonzero(x[a]!=x[b])
    take=rng.permutation(take)
    return np.array([a[take],b[take]])

def matched(task):
    file,mode=task
    r=next(z for z in json.loads((SRC/file).read_text()) if z['mode']==mode)
    ds,s,f,k=r['ds'],r['seed'],r['fold'],r['k']
    key,path,sha,tr,te,y,ref,z=context(ds,s,f)
    assert sha==r['sha']
    order=[ref['names'].index(x) for x in r['fields']]
    a,b=z[order].T[tr].copy(),z[order].T[te].copy()
    if mode=='gain':
        tree=BallTree(**OPTIONS).fit(a[:,:-1].copy(),y[tr])
        g=tree.predict(b[:,:-1].copy())
    else:
        q,qt=[np.load(P1/ds/key/'100'/(p+'.npy'),mmap_mode='r')[order[:-1]] for p in ('q','testq')]
        scale=np.maximum(q.max(1),1).astype(float)
        tree=BallTree(**dict(OPTIONS,purity_mode='bic')).fit(np.ascontiguousarray(q.T/scale),y[tr])
        g=tree.predict(np.ascontiguousarray(qt.T/scale))
    top=r['top']
    ix,n,nv,bits,held=np.array(r['leaves']).T
    ix=ix.astype(int)
    assert np.array_equal(ix,np.arange(len(ix))) and np.array_equal(np.bincount(g,minlength=len(ix)),nv)
    lo=ix[np.argsort(np.round(bits,12),kind='stable')]
    lo=lo[(lo!=top)&(bits[lo]<bits[top]-1e-10)]
    low=lo[:np.searchsorted(n[lo].cumsum(),len(tr)*.2)+1]
    high=np.flatnonzero(g==top);low=np.flatnonzero(np.isin(g,low))
    assert len(low)==r['low_n'] and np.array_equal(te[high],np.load(SRC/f'{ds}_{s}_{f}_{k}_{mode}.npy'))
    x=b[:,-1]
    rng=np.random.default_rng(s*1000+f*10+k)
    idx=[high,low,np.arange(len(te))]
    m=min(2500,len(te)//20,*(pairs(a0,x,rng).shape[1] for a0 in idx))
    res=dict(ds=ds,seed=s,fold=f,k=k,mode=mode,changed=2*m,field=r['fields'][-1],reps=[])
    if m>=16:
        clf=RandomForestClassifier(n_estimators=64,n_jobs=1,random_state=s,class_weight='balanced').fit(a,y[tr])
        pred=clf.predict(b)
        c=int(y.max()+1); yt=y[te].astype(int)
        full=matrix(yt,pred,c)
        baseline=metrics(full)[0]
        assert abs(baseline-r['baseline'])<1e-10
        for rep in range(5):
            change={}
            for arm,a0 in zip(['high','low','random'],idx):
                chosen=pairs(a0,x,rng)[:,:m]
                rows=chosen.ravel()
                z0=b[rows].copy()
                z0[:,-1]=x[chosen[::-1].ravel()]
                assert len(np.unique(rows))==2*m and (z0[:,-1]!=x[rows]).all()
                alt=full-matrix(yt[rows],pred[rows],c)+matrix(yt[rows],clf.predict(z0),c)
                change[arm]=100*(baseline-metrics(alt)[0])
            res['reps'].append(change)
    save(OUT/file,res)
    return file,m

if __name__=='__main__':
    tasks=[]
    for file in sorted(SRC.glob('[EX]*.json')):
        r=json.loads(file.read_text())[0]
        if r['changes']: tasks.append((file.name,r['mode']))
    assert len(tasks)==92
    run(matched,tasks,12)
    save(OUT/'complete.json',dict(tasks=len(tasks)))