"""Separate B/M paths. A matched CART receives only the training capacity schedule."""
import time,os,resource
from multiprocessing import get_context
from scripts.hierarchy_select import cohort,encode,read,save,SEEDS,Path,np
from gbfs.holdout.boundary import select,MODES
out=Path(os.environ['IFFS_OUT'])
def work(job):
    s,t,m=job
    q,names,yt,gt=records[s]
    stem=f'{d}_{s}_{t}'
    targets=None
    if m.startswith('Tree'):
        targets=[z['balls'] for z in read(out/(stem+'_Full.json'))['steps']]
    start=time.process_time()
    a=select(q,yt if t=='M' else (yt>0).astype(int),names,gt,s,m,targets)
    a.update(ds=d,task=t,seed=s,method=m,n=len(yt),names=names,split=meta['splits'][str(s)]['sha256'],
             peak_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,cpu=time.process_time()-start)
    save(out/(stem+'_'+m+'.json'),a)
    return stem,m,len(a['cols']),a['steps'][-1]['balls'],round(a['steps'][-1]['seconds'],2)
if __name__=='__main__':
    for d in ('X','Edge'):
        meta,x,y,g,splits=cohort(d)
        records={}
        for s in SEEDS:
            tr=np.flatnonzero(splits[s]==0)
            _,q,names,_=encode(x,tr,meta['names'])
            records[s]=(np.ascontiguousarray(q),names,y[tr],g[tr])
        print('verified',d,meta['raw'],len(y),flush=True)
        with get_context('fork').Pool(16,maxtasksperchild=1) as pool:
            for modes in [MODES[:2],MODES[2:]]:
                for r in pool.imap_unordered(work,[(s,t,m) for m in modes for t in 'MB' for s in SEEDS]):print(r,flush=True)
        save(out/(d+'.done'),True)
        del records,x,y,g
