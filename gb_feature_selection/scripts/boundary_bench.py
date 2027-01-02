"""Paired update benchmark. Rebuild and incremental consume the identical Full field sequence."""
from scripts.boundary_run import Path,read,save,cohort,encode,np,SEEDS,os,get_context,time
from gbfs.holdout.boundary import BallTree,OPTIONS,incremental,describe
import sys
out=Path(os.environ['IFFS_OUT'])
src=Path(sys.argv[1])
def measure(job):
    s,t=job
    q,names,yt=records[s]
    if t=='B':yt=(yt>0).astype(int)
    a=read(src/f'{d}_{s}_{t}_Full.json')
    assert a['split']==meta['splits'][str(s)]['sha256'] and names==a['names']
    rows=[]
    total={'Incremental':0.,'Rebuild':0.}
    cpu=total.copy()
    for k in range(1,13):
        x=np.ascontiguousarray(q[a['cols'][:k]].T,dtype=float)
        x/=np.maximum(1,x.max(0))
        for mode in (list(total) if (s+k)%2 else list(total)[::-1]):
            start=time.perf_counter()
            cc=time.process_time()
            if mode=='Rebuild' or k==1:
                g=BallTree(**dict(OPTIONS,purity_mode='bic')).fit(x,yt).predict(x)
            else:g,_=incremental(x,prev,yt,counts)
            h,mu,r=describe(x,g,yt)
            cpu[mode]+=time.process_time()-cc
            total[mode]+=time.perf_counter()-start
            if mode=='Incremental':
                prev,counts=g,h
                z=a['steps'][k-1]
                assert z['balls']==len(h) and abs(z['purity']-h.max(1).sum()/len(yt))<1e-10
            rows.append(dict(dataset=d,task=t,seed=s,k=k,mode=mode,seconds=total[mode],cpu=cpu[mode],balls=len(h)))
    save(out/f'{d}_{s}_{t}.json',rows)
    return job
if __name__=='__main__':
    for d in ('X','Edge'):
        meta,x,y,_,splits=cohort(d)
        records={}
        for s in SEEDS:
            tr=np.flatnonzero(splits[s]==0)
            _,q,names,_=encode(x,tr,meta['names'])
            records[s]=(np.ascontiguousarray(q),names,y[tr])
        with get_context('fork').Pool(4,maxtasksperchild=1) as pool:
            for j in pool.imap_unordered(measure,[(s,t) for s in SEEDS for t in 'MB']):print(d,j,flush=True)
        save(out/(d+'.done'),True)
        records.clear()
