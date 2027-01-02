"""Fresh worker per path. Reuse frozen splits and previous paths only for identity checks."""
import os,time,resource,sys
from multiprocessing import get_context
from scripts.hierarchy_select import cohort,encode,read,save,SEEDS,rebuild,forward,Path,np
from gbfs.holdout.normalized import MODES,path
from scripts.compare_rank import choose
root=Path(os.environ['IFFS_OUT'])
def run(job):
    s,mode=job
    z,q,names,tr,yt,gt=records[s]
    old=read(Path('prior')/f'{ds}_{s}.json')
    assert old['names']==names and old['split']==meta['splits'][str(s)]['sha256']
    st=time.perf_counter()
    cpu=time.process_time()
    if mode in MODES:
        cols,steps=path(q,yt,names,gt,s,12,rebuild,mode)
        if mode=='Raw':
            assert cols==old['paths']['H']['cols']
            for a,b in zip(steps,old['paths']['H']['steps']):
                assert a['balls']==b['balls'] and all(np.allclose(v[:2],b['scores'][f][:2]) for f,v in a['scores'].items())
    elif mode in ('M','B'):
        label=yt if mode=='M' else (yt>0).astype(int)
        cols,steps=forward(q,label,names,gt,s,'NoBIC',12,lambda:{},rebuild)
        oldcols=old['paths'][mode]['cols']
        assert cols[:len(oldcols)]==oldcols
    else:
        task,method=mode.split('_')
        label=yt if task=='M' else (yt>0).astype(int)
        cols,_=choose(method+'-12',z[:,tr].T.copy(),label,q,ds,s,tr)
        steps=[]
    assert len(cols)==len(set(cols))
    save(root/'paths'/f'{ds}_{s}_{mode}.json',dict(ds=ds,seed=s,mode=mode,split=old['split'],
         names=names,cols=cols,steps=steps,seconds=time.perf_counter()-st,cpu=time.process_time()-cpu,
         rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    return ds,s,mode,len(cols),round(time.perf_counter()-st,2)
if __name__=='__main__':
    (root/'paths').mkdir()
    for ds in ('X','Edge'):
        meta,x,y,g,splits=cohort(ds)
        records={}
        for s in SEEDS:
            tr=np.flatnonzero(splits[s]==0)
            z,q,names,_=encode(x,tr,meta['names'])
            records[s]=(z,np.ascontiguousarray(q),names,tr,y[tr],g[tr])
        print('verified',ds,meta['raw'],len(y),flush=True)
        modes=MODES+('M','B')+tuple(t+'_'+m for t in 'MB' for m in ('RF','Fisher','ReliefF'))
        with get_context('fork').Pool(12,maxtasksperchild=1) as pool:
            for r in pool.imap_unordered(run,[(s,m) for m in modes for s in SEEDS]):print(r,flush=True)
        save(root/(ds+'.done'),True)
        del records,x,y,g
