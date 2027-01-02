"""Budget matching without padding after natural termination, plus binary controls."""
import time,json,resource,sys
import numpy as np
from pathlib import Path
from multiprocessing import get_context
from scripts.forward_run import save,get_data,verify,source,SEEDS,OUT,fit,forward,file_hash

def process(job):
    ds,s,t=job
    key=f'{ds}_{s}_{t}'
    dest=OUT/key
    dest.mkdir()
    tr,va,te,y,z,q,names,_=get_data(ds,s,t)
    groups=np.load(source(ds)/'groups.npy')[tr]
    h=file_hash(source(ds)/f'{s}.npy')
    budget={m:k for d,i,m,k,digest in targets if d==ds and i==s and digest==h}
    assert len(budget)==4
    extra=t=='multiclass'
    if not extra:budget={'binary':5}
    yt=y[tr]
    start=time.perf_counter()
    cpu=time.process_time()
    def timer():
        return dict(seconds=time.perf_counter()-start,cpu=time.process_time()-cpu,
                    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    cols,steps=forward(q,yt,names,groups,s,'Full',max(budget.values()),timer)
    if extra:
        previous=json.loads((root/f'{ds}_{s}_Full.json').read_text())
        assert cols[:12]==previous['cols']
    save(dest/'path.json',dict(ds=ds,seed=s,task=t,budget=budget,cols=cols,steps=steps,split=h))
    print(key,'selected',len(cols),flush=True)
    for k in sorted(set(budget.values())):
        if k==0 or (extra and k in (2,3,5,8,12)):continue
        actual=min(len(cols),k)
        p=dest/f'k{actual}.json'
        if p.exists():continue
        ix=sorted(cols[:actual])
        r=fit(z[ix].T,y,tr,va,te,s,dest,ix,None)[0]
        save(p,r)
    return key

if __name__=='__main__':
    root=Path(sys.argv[1])
    targets=json.loads(Path(sys.argv[2]).read_text())
    for d in ('Edge','X'):print(d,verify(d)['kept'])
    with get_context('fork').Pool(6,maxtasksperchild=1) as pool:
        done=[]
        for k in pool.imap_unordered(process,[(d,s,t) for t in ('multiclass','binary') for s in SEEDS for d in ('Edge','X')]):
            done.append(k)
            print('finished',k,flush=True)
    save(OUT/'done.json',done)
