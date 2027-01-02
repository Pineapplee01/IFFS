"""Freeze all paths before the new model evaluations. Never fill exhausted paths."""
from pathlib import Path
import csv,os,sys,time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from gbfs.holdout.hierarchy import hierarchy
from scripts.paired_task import SEEDS,read,save,rebuild,forward,encode
from scripts.paired_cohort import load
base=Path('verified/paired_tasks_20270102')
budgets=(2,3,5,8,12)

def cohort(d):
    if 'IFFS_REGISTRIES' not in os.environ:return load(d)
    from gbfs.holdout.reliable_run import verify,source
    p=source(d)
    return verify(d),np.load(p/'data.npy',mmap_mode='r'),np.load(p/'y.npy'),np.load(p/'groups.npy'),{s:np.load(p/f'{s}.npy') for s in SEEDS}

def select_one(d,s,data,folder):
    meta,x,y,g,splits=data
    tr=np.flatnonzero(splits[s]==0)
    z,q,names,_=encode(x,tr,meta['names'])
    del z
    q=np.ascontiguousarray(q)
    yt=y[tr]
    gt=g[tr]
    old=base/f'{d}_{s}'
    frozen=read(old/'frozen.json')
    assert names==frozen['names'] and meta['splits'][str(s)]['sha256']==frozen['split']
    args=(q,yt,names,gt,s)
    paths={}
    for method in ('H','M'):
        start=time.perf_counter()
        if method=='H':cols,steps=hierarchy(*args,12,rebuild)
        else:
            cols,steps=forward(*args,'NoBIC',12,lambda:{},rebuild)
            assert cols[:5]==read(old/'M.json')['cols']
        assert len(cols)==len(set(cols)) and len(cols)>=5
        paths[method]=dict(cols=cols,steps=steps,seconds=time.perf_counter()-start)
    paths['B']=dict(cols=read(old/'B.json')['cols'])
    save(folder/f'{d}_{s}.json',dict(ds=d,seed=s,split=frozen['split'],names=names,paths=paths))
    print(d,s,[(m,len(v['cols']),v['cols'][:5]) for m,v in paths.items()],flush=True)

if __name__=='__main__':
    out=Path(sys.argv[1])
    out.mkdir()
    for d in sys.argv[2:]:
        data=cohort(d)
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(lambda s:select_one(d,s,data,out),SEEDS))
        del data
        save(out/(d+'.done'),list(SEEDS))
