"""Follow-up checks of the geometry arm. Hold model settings and split seeds unchanged."""
import json,sys,resource,time
from pathlib import Path
import numpy as np
from multiprocessing import get_context
from scripts.forward_geometry import rebuild
from scripts.forward_run import SEEDS,verify,OUT,save,source,get_data,fit,file_hash,forward

def run(job):
    d,s,v,t=job
    dest=OUT/f'{d}_{s}_{v}_{t}'
    dest.mkdir()
    tr,va,te,y,z,q,names,_=get_data(d,s,t)
    yt=y[tr]
    groups=np.load(source(d)/'groups.npy')[tr]
    start=time.perf_counter()
    cpu=time.process_time()
    def timer():
        return dict(seconds=time.perf_counter()-start,cpu=time.process_time()-cpu,
                    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    ext=v=='Full' and t=='multiclass'
    cols,steps=forward(q,yt,names,groups,s,v,12 if ext else 5,timer,rebuild)
    assert len(cols)==(12 if ext else 5)
    save(dest/'path.json',dict(ds=d,seed=s,task=t,variant=v,steps=steps,cols=cols,split=file_hash(source(d)/f'{s}.npy')))
    if ext:
        prev=json.loads((geom/f'{d}_{s}'/'path.json').read_text())
        assert cols[:5]==prev['cols']
        assert all(abs(x['score']-a['score'])<1e-10 for x,a in zip(steps,prev['steps']))
    for k in ((2,3,8,12) if ext else (5,)):
        ix=sorted(cols[:k])
        save(dest/f'k{k}.json',fit(z[ix].T,y,tr,va,te,s,dest,ix,None)[0])
    return dest.name
if __name__=='__main__':
    geom=Path(sys.argv[1])
    for d in ('Edge','X'):print(d,verify(d)['kept'])
    work=[(d,s,v,'multiclass') for v in ('Full','Raw','Class','Check','NoBIC') for s in SEEDS for d in ('Edge','X')]
    work.extend((d,s,'Full','binary') for s in SEEDS for d in ('Edge','X'))
    with get_context('fork').Pool(15,maxtasksperchild=1) as pool:
        done=[]
        for k in pool.imap_unordered(run,work):
            print(k,flush=True)
            done.append(k)
    save(OUT/'done.json',done)
