"""Paired within-process candidate-kernel benchmark on frozen GB prefixes."""
import os,sys,time
from multiprocessing import get_context
from scripts.hierarchy_select import Path,SEEDS,read,save,encode,cohort,np,rebuild
from gbfs.holdout.partitions import halves
from gbfs.holdout.block_scores import block_scores
root=Path(os.environ['IFFS_OUT'])
src=Path(sys.argv[1])
def measure(job):
    s,t=job
    ref=read(src/f'{d}_{s}_{t}_GB.json')
    q,names,y0,gt=records[s]
    yt=y0 if t=='M' else (y0>0).astype(int)
    code=halves(gt,71000+s)*(int(yt.max())+1)+yt
    rows=[]
    for k in (2,3,5,8,12):
        cols=ref['cols'][:k-1]
        g=rebuild(q[cols],yt).astype(np.int64)
        assert np.bincount(g).tolist()==ref['steps'][k-2]['sizes']
        for rep,flag in enumerate([False,True,True,False] if (s+k)%2 else [True,False,False,True]):
            start=time.perf_counter()
            name,scores,live=block_scores(q,yt,names,code,cols,g,flag)
            secs=time.perf_counter()-start
            assert abs(scores[name]-scores[names[ref['cols'][k-1]]])<1e-11 and max(abs(v-ref['steps'][k-1]['scores'][f]) for f,v in scores.items())<1e-9
            rows.append(dict(dataset=d,task=t,seed=s,k=k,rep=rep,active=flag,seconds=secs,
                    rows=len(g),balls=live,parents=int(g.max()+1),N=len(g)))
    save(root/f'{d}_{s}_{t}.json',rows)
    return job
if __name__=='__main__':
    assert (src/'Edge.done').exists()
    for d in ('X','Edge'):
        meta,x,y,g,splits=cohort(d)
        records={}
        for s in SEEDS:
            tr=np.flatnonzero(splits[s]==0)
            _,q,names,_=encode(x,tr,meta['names'])
            records[s]=(np.ascontiguousarray(q),names,y[tr],g[tr])
        with get_context('fork').Pool(3,maxtasksperchild=1) as pool:
            for j in pool.imap_unordered(measure,[(s,t) for s in SEEDS for t in 'BM']):print(d,j,flush=True)
        save(root/(d+'.done'),True)
