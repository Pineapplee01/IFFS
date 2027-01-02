"""Fresh Linux worker per scaling condition. Inputs from the locked safe and P1 runs."""
import ctypes,json,os,resource,time,multiprocessing as mp
from pathlib import Path
import numpy as np
from gbfs.balls import BallTree
from scripts.safe_rank import score,encode,OPTIONS
from scripts.natural_cv import BASE,context,SEEDS,OUT,save
from scripts.full_data import SOURCES,ROOT,file_hash

P1=Path('runs/full3_20270101_002949_1523601')
clock=time.perf_counter

def load(ds,s,f,pct=100):
    key,path,sha,tr,te,y,ref,z=context(ds,s,f)
    meta=json.loads((path/'registry.json').read_text())
    assert meta['sha256']==SOURCES[ds][3] and meta['n']==len(y)
    if pct<100:
        with np.load(P1/ds/key/'sampling.npz') as a:
            assert np.array_equal(tr,a['dev']) and np.array_equal(te,a['test'])
            tr=tr[a['level']<=pct]
    z2,q,names,_=encode(np.load(path/'data.npy',mmap_mode='r'),tr,meta['names'])
    if pct==100:
        assert names==ref['names'] and np.array_equal(z2,z)
    h=ctypes.CDLL(str((BASE/'counts.so').resolve()))
    h.gains.restype=None
    return z2,q,names,y,tr,te,ref,h,sha

def cost(task):
    ds,s,f,pct,d,leaf,mode=task
    z,q,names,y,tr,te,ref,h,sha=load(ds,s,f,pct)
    idx=np.sort(np.random.default_rng(s+f).permutation(len(q))[:d]) if d else np.arange(len(q))
    z=np.ascontiguousarray(z[idx][:,tr])
    q=np.ascontiguousarray(q[idx])
    y=y[tr]
    standard=pct==100 and not d and leaf==32
    limit=12 if standard else 5
    seq=[]; rows=[]; build=calc=0.
    start=clock()
    for j in range(limit):
        t=clock()
        g=np.zeros(len(y),np.int64)
        if j and mode=='V5':
            a=z[seq].T.copy()
            tree=BallTree(**dict(OPTIONS,min_leaf=leaf)).fit(a,y)
            g=tree.predict(a)
        u=clock()
        build+=u-t
        if not j: vals=score(q,y,g,[None],[],h)
        elif mode=='CMIM': vals=np.minimum(vals,score(q,y,g,[q[seq[-1]]],seq,h))
        else: vals=score(q,y,g,[q[i] for i in seq],seq,h)
        vals[seq]=-np.inf
        seq.append(int(np.flatnonzero(vals>=vals.max()-1e-10)[0]))
        calc+=clock()-u
        if standard: assert seq==ref['ranks'][mode]['order'][:j+1]
        if j+1 in [2,3,5,8,12]:
            rows.append(dict(ds=ds,seed=s,fold=f,pct=pct,n=len(y),d=len(q),d_limit=d,leaf=leaf,
                 mode=mode,k=j+1,seconds=clock()-start,build=build,score=calc,groups=int(g.max()+1),
                 peak_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,sha=sha,
                 fields=[names[idx[i]] for i in seq]))
    save(OUT/('_'.join(map(str,task))+'.json'),rows)
    return task

def run(fn,tasks,jobs):
    with mp.get_context('fork').Pool(jobs,maxtasksperchild=1) as pool:
        for i,r in enumerate(pool.imap_unordered(fn,tasks),1): print(i,len(tasks),r,flush=True)

if __name__=='__main__':
    for ds,(fn,n,c,digest) in SOURCES.items():
        assert file_hash(ROOT/fn)==digest
        print(ds,n,digest)
    folds=[(ds,s,f) for s in SEEDS for f in range(1,4) for ds in ('X','Edge')]
    tasks=[(*a,100,0,32,m) for m in ['V5','CMIM'] for a in folds]
    tasks.extend((*a,p,d,l,'V5') for p,d,l in [
        (1,0,32),(3,0,32),(10,0,32),(30,0,32),(100,10,32),(100,20,32),
        (100,30,32),(100,40,32),(100,0,16),(100,0,128)] for a in folds if a[1]==42)
    run(cost,tasks,8)
    save(OUT/'complete.json',dict(tasks=len(tasks)))