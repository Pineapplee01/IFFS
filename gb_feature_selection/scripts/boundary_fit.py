"""Freeze all choices and reuse identical supervised fits under the same group locks."""
from scripts.hierarchy_eval import read,save,encode,cohort,budgets,fit,SEEDS,np,Path
from gbfs.holdout.boundary import MODES
from multiprocessing import get_context
import os,sys,time,resource
root=Path(os.environ['IFFS_OUT'])
src=Path(sys.argv[1])
registry=Path(os.environ['IFFS_REGISTRIES'])
cache_dirs=[registry/x for x in (
 'partition_lpuTcdSu/gb_feature_selection/runs/hierarchy_20270102_154558_3539423',
 'partition_lpuTcdSu/strict/gb_feature_selection/runs/hierarchy_20270102_154922_3549580',
 'norm_Oqp6OKNL/gb_feature_selection/runs/hierarchy_20270102_142703_3428672')]
records={}
def prepare(s):
    stem=f'{d}_{s}'
    dst=root/stem
    dst.mkdir()
    split=meta['splits'][str(s)]['sha256']
    parts=[np.flatnonzero(splits[s]==i) for i in range(3)]
    z,_,names,_=encode(x,parts[0],meta['names'])
    items={}
    prior=[]
    for old in cache_dirs:
        p=old/stem/'plan.json'
        if not p.exists():continue
        a=read(p)
        assert a['split']==split and a['names']==names and a['seed']==s
        prior.append((p.parent,a['items']))
    def add(t,m,ix):
        key=t+'_'+'_'.join(map(str,sorted(ix)))
        r=items.setdefault(key,dict(target=t,cols=sorted(ix),uses=[]))
        r['uses'].append((m,ix))
    for t in 'BM':
        for m in MODES:
            a=read(src/f'{stem}_{t}_{m}.json')
            assert a['names']==names and a['split']==split
            for k in budgets:
                if len(a['cols'])>=k:add(t,m,a['cols'][:k])
            # Same training prefix and same membership. Only change fifth-step score.
            if m=='Full' and len(a['cols'])>=5:
                step=a['steps'][4]
                for method,w1,w2 in [('FixedLocal',0,0),('FixedNoEdge',0,.2),('FixedNoRare',.35,0)]:
                    val={f:v[0]+step['peak']*(w1*v[1]+w2*v[2]) for f,v in step['scores'].items()}
                    winner=next(f for f,v in val.items() if v>=max(val.values())-1e-12)
                    add(t,method,a['cols'][:4]+[names.index(winner)])
    for key,r in items.items():
        for directory,index in prior:
            if key not in index or 'link' in index[key]:continue
            cached=index[key]
            assert cached['cols']==r['cols'] and cached['target']==r['target']
            r['cache']=cached['cache'] if 'cache' in cached else read(directory/key/'result.json')
            r['origin']=directory.parent.name
            break
    save(dst/'plan.json',dict(ds=d,seed=s,split=split,names=names,items=items))
    records[s]=(z,parts,dst,items)
def worker(job):
    s,key=job
    z,parts,dst,items=records[s]
    r=items[key]
    p=dst/key
    p.mkdir()
    start=time.perf_counter()
    fit(z[r['cols']].T,y if r['target']=='M' else binary,*parts,s,p)
    save(p/'cost.json',dict(seconds=time.perf_counter()-start,peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
    return job
if __name__=='__main__':
    for d in ('X','Edge'):
        while not (src/(d+'.done')).exists():time.sleep(5)
        meta,x,y,g,splits=cohort(d)
        binary=(y>0).astype(int)
        for s in SEEDS:prepare(s)
        jobs=[(s,key) for s in SEEDS for key,r in records[s][-1].items() if 'cache' not in r]
        jobs.sort(key=lambda job:(5,8,12,2,3).index(len(records[job[0]][-1][job[1]]['cols'])))
        print(d,'new',len(jobs),'cached',sum(len(v[-1]) for v in records.values())-len(jobs),flush=True)
        with get_context('fork').Pool(24,maxtasksperchild=2) as pool:
            for i,result in enumerate(pool.imap_unordered(worker,jobs)):print(d,i+1,result,flush=True)
        save(root/(d+'.done'),True)
        records.clear()
