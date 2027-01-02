"""Frozen multiclass holdouts. Independent train-only paths, one test per unique subset."""
import json,sys,time,resource,traceback
from pathlib import Path
from multiprocessing import get_context
import numpy as np
from gbfs.holdout.forward import forward,VARIANTS
from gbfs.holdout.reliable_run import verify,get_data,source,OUT,SEEDS,file_hash
from gbfs.holdout.reliable_eval import fit

def save(p,x):
    with p.open('x') as f:json.dump(x,f,allow_nan=False)

def select(job):
    ds,s,v=job
    tr,va,te,y,z,q,names,_=get_data(ds,s,'multiclass')
    training=y[tr]
    groups=np.load(source(ds)/'groups.npy')[tr]
    rare=(np.argsort(np.bincount(training)[1:],kind='stable')[:3]+1).tolist()
    start=time.perf_counter()
    cpu=time.process_time()
    def timer():
        return dict(seconds=time.perf_counter()-start,cpu=time.process_time()-cpu,
                    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    cols,steps=forward(q,training,names,groups,s,v,12,timer)
    key=f'{ds}_{s}_{v}'
    save(OUT/(key+'.json'),dict(ds=ds,seed=s,variant=v,n=len(tr),d=len(names),names=names,
            split=file_hash(source(ds)/f'{s}.npy'),rare=rare,train_counts=np.bincount(training).tolist(),
            cols=cols,steps=steps))
    return key,len(steps),round(steps[-1]['seconds'],2) if steps else None

def classify(job):
    ds,s,cols,uses=job
    dest=OUT/(ds+'_'+str(s)+'_'+'_'.join(map(str,cols)))
    dest.mkdir()
    tr,va,te,y,z,q,names,_=get_data(ds,s,'multiclass')
    assert all(sorted(fields)==sorted(names[i] for i in cols) for _,fields in uses)
    r=fit(z[list(cols)].T,y,tr,va,te,s,dest,list(cols),None)[0]
    save(dest/'result.json',dict(ds=ds,seed=s,uses=uses,**r))
    return dest.name,len(uses),round(r['f1'],5)

def plan(root):
    tasks={}
    paths=[]
    for ds in ('Edge','X'):
        for s in SEEDS:
            for v in VARIANTS:
                p=root/f'{ds}_{s}_{v}.json'
                r=json.loads(p.read_text())
                assert r['split']==file_hash(source(ds)/f'{s}.npy')
                paths.append([p.name,file_hash(p)])
                for k in (5,2,3,8,12):
                    if len(r['cols'])<k:continue
                    cols=tuple(sorted(r['cols'][:k]))
                    tasks.setdefault((ds,s,cols),[]).append([v,[a['field'] for a in r['steps'][:k]]])
    save(OUT/'frozen.json',paths)
    return sorted([(*key,val) for key,val in tasks.items()],key=lambda j:((5,2,3,8,12).index(len(j[2])),j[1],j[0]))

def run(job):
    try:return fn(job)
    except Exception:
        print('FAILED',job,traceback.format_exc(),flush=True)
        return None

if __name__=='__main__':
    for ds in ('Edge','X'):print(ds,verify(ds)['kept'],flush=True)
    if sys.argv[1]=='select':
        fn=select
        work=[(d,s,v) for v in VARIANTS for s in SEEDS for d in ('Edge','X')]
    else:
        fn=classify
        work=plan(Path(sys.argv[2]))
    print('jobs',len(work),flush=True)
    with get_context('fork').Pool(12,maxtasksperchild=1) as pool:
        result=[]
        for item in pool.imap_unordered(run,work):
            print(item,flush=True)
            result.append(item)
    assert all(result)
    save(OUT/'done.json',result)
