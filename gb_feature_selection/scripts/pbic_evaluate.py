"""Read a sealed selection run. All interventions cover the same number of changed rows."""
from scripts.pbic_select import *
from scripts.e123_regions import matrix,metrics,RandomForestClassifier
from scripts.e123_matched import pairs
import hashlib
SRC=Path(sys.argv[1])
CORE=('P1','G1','Tip','G1-Tip')
def population(v,item):
    bits=np.array(item['bits']);n=np.array(item['support'])
    top=item['top']
    lo=np.argsort(np.round(bits,12),kind='stable')
    lo=lo[(lo!=top)&(bits[lo]<bits[top]-1e-10)]
    lo=lo[:np.searchsorted(n[lo].cumsum(),n.sum()*.2)+1]
    return [np.flatnonzero(v==top),np.flatnonzero(np.isin(v,lo)),np.arange(len(v))]

def swaps(model,test,col,pred,y,c,full,f1,pools,m,seed):
    vals=test[:,col]
    rng=np.random.default_rng(seed)
    results=[]
    for _ in range(5):
        ix=[pairs(pool,vals,rng)[:,:m] for pool in pools]
        ids=np.concatenate([a.ravel() for a in ix])
        change=test[ids].copy()
        change[:,col]=vals[np.concatenate([a[::-1].ravel() for a in ix])]
        assert (change[:,col]!=vals[ids]).all()
        alt=model.predict(change).reshape(3,-1)
        losses=[]
        for i,rows in enumerate(ids.reshape(3,-1)):
            diff=full-matrix(y[rows],pred[rows],c)+matrix(y[rows],alt[i],c)
            losses.append(100*(f1-metrics(diff)[0]))
        results.append(losses)
    return results

def evaluate(task):
    ds,s,f,k=task
    stem='_'.join(map(str,task))
    data=read(SRC/(stem+'.json'))
    src,sha,tr,te,y,z,q,qt,names,ix=parts(*task)
    assert sha==data['sha']
    raw=read(BASE/ds/'registry.json')['names']
    assert data['prefix']==[names[i] for i in ix]
    rare=read(src.parent/'sample.json')['rare']
    yt=y[tr].astype(int);yv=y[te].astype(int); c=int(y.max()+1)
    routes=np.load(SRC/(stem+'.npz'))
    rows={};pools={};capacities={};key=s*1000+f*10+k
    for method in METHODS:
        v=routes[method].astype(int);item=data['methods'][method]
        j=item['j'];m=item['m'];top=item['top']
        held=contribution(v,yv,np.zeros(len(v),int),qt[j],m)
        n=np.bincount(v,minlength=m)
        pool=population(v,item)
        bits=np.array(item['bits'])
        shares=bits/max(bits.sum(),1e-15)
        testshare=held/max(held.sum(),1e-15)
        eligible=bool(m>1 and item['score']>1e-10)
        r=dict(field=names[j],balls=m,positive=item['positive'],ties=item['ties'],bits=item['score'],
            share=item['share'],test_bits=held.sum(),held_top=held[top],held_n=int(n[top]),eligible=eligible,
            held_share=testshare[top] if held.sum()>1e-10 else None,
            tv=.5*np.abs(shares-testshare).sum() if eligible and held.sum()>1e-10 else None,
            recovered=bool(eligible and held.sum()>1e-10 and held[top]>=held.max()-1e-10),
            empty=int((n==0).sum()),reps=[],capacity=0,changed=0)
        rows[method]=r
        if k in (5,8) and method in CORE and eligible:
            pools[method]=pool
            vals=z[j,te]
            rng=np.random.default_rng(key)
            cap=min(2500,len(te)//20,*(pairs(a,vals,rng).shape[1] for a in pool))
            r['capacity']=cap*2
            if cap>=16: capacities[method]=cap
    # Use a common number of exchanges across all evaluable variants, even if their fields differ.
    count=min(capacities.values(),default=0)
    for j in sorted(set(d['j'] for d in data['methods'].values())):
        subset=[m for m in METHODS if data['methods'][m]['j']==j]
        cols=sorted(ix+[j])
        tag='-'.join(str(raw.index(names[i])) for i in cols)
        cache=src/'eval'/(tag+'.json')
        old=read(cache) if cache.exists() else None
        if old: assert old['cols']==cols
        need=any(m in capacities for m in subset)
        if need or not old:
            a=z[cols].T.copy()
            train,test=a[tr],a[te]
            clf=RandomForestClassifier(n_estimators=64,n_jobs=1,random_state=s,class_weight='balanced').fit(train,yt)
            pred=clf.predict(test)
            cm=matrix(yv,pred,c)
            if old: assert np.array_equal(cm,old['cm']),(task,tag)
        else: cm=np.asarray(old['cm'])
        assert cm.sum()==len(te)
        f1,rec=metrics(cm)
        for m in subset:
            rows[m].update(f1=f1,far=1-rec[0],rare=rec[rare].mean(),recall=rec.tolist(),refit=bool(need or not old),
                           cached=bool(old),tag=tag)
            if m in capacities:
                rows[m].update(changed=count*2,reps=swaps(clf,test,cols.index(j),pred,yv,c,cm,f1,pools[m],count,key))
        if need or not old: del train,test,a,clf,pred
    save(OUT/(stem+'.json'),dict(ds=ds,seed=s,fold=f,k=k,sha=sha,train=len(tr),test=len(te),prefix=data['prefix'],rows=rows))
    return task

if __name__=='__main__':
    assert read(SRC/'complete.json')['tasks']==150
    files=sorted(list(SRC.glob('[EX]*.json'))+list(SRC.glob('*.npz')))
    assert len(files)==300
    save(OUT/'lock.json',{p.name:file_hash(p) for p in files})
    tasks=[(ds,s,f,k) for k in (5,8,12,3,2) for s in SEEDS for f in [1,2,3] for ds in ['X','Edge']]
    run(evaluate,tasks,int(os.getenv('PBIC_JOBS','16')))
    save(OUT/'complete.json',dict(tasks=len(tasks),src=str(SRC)))