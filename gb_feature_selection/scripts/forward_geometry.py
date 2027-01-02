"""Secondary ablation. Repartition using P1's original Lloyd tree after each selection."""
import time,resource,json
import numpy as np
from multiprocessing import get_context
from scripts.forward_run import OUT,save,get_data,SEEDS,source,verify,file_hash,fit,forward
from gbfs.balls import BallTree
from gbfs.holdout.ranking import OPTIONS

def rebuild(q,y):
    a=np.ascontiguousarray(q.T,dtype=float)
    a/=np.maximum(1,a.max(0))
    return BallTree(**dict(OPTIONS,purity_mode='bic')).fit(a,y).predict(a)

def task(job):
    d,s=job
    dest=OUT/f'{d}_{s}'
    dest.mkdir()
    tr,va,te,y,z,q,names,_=get_data(d,s,'multiclass')
    groups=np.load(source(d)/'groups.npy')[tr]
    yt=y[tr]
    start=time.perf_counter()
    cpu=time.process_time()
    def timer():
        return dict(seconds=time.perf_counter()-start,cpu=time.process_time()-cpu,
                    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    cols,steps=forward(q,yt,names,groups,s,'Full',5,timer,rebuild)
    assert len(cols)==5
    save(dest/'path.json',dict(ds=d,seed=s,steps=steps,cols=cols,split=file_hash(source(d)/f'{s}.npy')))
    cols=sorted(cols)
    save(dest/'result.json',fit(z[cols].T,y,tr,va,te,s,dest,cols,None)[0])
    return dest.name

if __name__=='__main__':
    for d in ('Edge','X'):print(d,verify(d)['kept'])
    with get_context('fork').Pool(6,maxtasksperchild=1) as pool:
        done=[]
        for k in pool.imap_unordered(task,[(d,s) for s in SEEDS for d in ('X','Edge')]):
            print(k,flush=True)
            done.append(k)
    save(OUT/'done.json',done)
