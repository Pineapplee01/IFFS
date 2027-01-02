"""Bounded CPU-only paths on the original holdout registry."""
import os,time,resource,sys
from multiprocessing import get_context
from scripts.hierarchy_select import cohort,encode,read,save,SEEDS,Path,np
from gbfs.holdout.partitions import run,METHODS
root=Path(os.environ['IFFS_OUT'])
previous=Path(os.environ['IFFS_REGISTRIES'])/'norm_Oqp6OKNL/gb_feature_selection/runs/hierarchy_20270102_142459_3422632/paths'
def work(job):
    seed,t,mode=job
    stem=f'{ds}_{seed}_{t}'
    q,names,yt,gt=records[seed]
    old=read(previous/(stem+'.json'))
    assert old['split']==meta['splits'][str(seed)]['sha256'] and old['names']==names
    ref=read(root/(stem+'_GB.json')) if mode=='Random' else None
    labels=yt if t=='M' else (yt>0).astype(int)
    cpu=time.process_time()
    a=run(q,labels,names,gt,seed,mode,old,ref)
    a.update(ds=ds,seed=seed,task=t,method=mode,n=len(yt),split=old['split'],names=names,
        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,cpu_with_diag=time.process_time()-cpu)
    save(root/(stem+'_'+mode+'.json'),a)
    return stem,mode,len(a['cols']),round(a['steps'][-1]['seconds'],2),sum(z['balls']!=z['target'] for z in a['steps'])
if __name__=='__main__':
    for ds in ('X','Edge'):
        meta,x,y,g,splits=cohort(ds)
        records={}
        for s in SEEDS:
            tr=np.flatnonzero(splits[s]==0)
            _,q,names,_=encode(x,tr,meta['names'])
            records[s]=(np.ascontiguousarray(q),names,y[tr],g[tr])
        print('verified',ds,meta['raw'],len(y),flush=True)
        with get_context('fork').Pool(16,maxtasksperchild=1) as pool:
            for modes in [('GB','CART'),('Active','KMeans','Random','LocalMatch','Local','Global')]:
                for r in pool.imap_unordered(work,[(s,t,m) for m in modes for t in 'MB' for s in SEEDS]):print(r,flush=True)
        save(root/(ds+'.done'),True)
        del records,x,y,g
