"""Only extend paths that could not attain the intended cardinality without ties."""
from scripts.partition_fit import *
from scripts.partition_run import previous
from gbfs.holdout.partitions import run
from collections import defaultdict
main=Path(sys.argv[2])
def repair_path(job):
    s,t,m=job
    z,q,parts,names=records[s]
    origin=read(previous/f'{d}_{s}_{t}.json')
    assert names==origin['names'] and origin['split']==meta['splits'][str(s)]['sha256']
    start=time.process_time()
    a=run(q,(y if t=='M' else binary)[parts[0]],names,g[parts[0]],s,m,origin,None,strict=True)
    a.update(ds=d,seed=s,task=t,method=m,n=len(parts[0]),split=origin['split'],names=names,
        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,cpu_with_diag=time.process_time()-start)
    assert all(z['balls']==z['target'] for z in a['steps']) and len(a['cols'])==12
    save(root/f'{d}_{s}_{t}_{m}.json',a)
    return job
def evaluate_extra(job):
    s,key=job
    z,_,parts,_=records[s]
    r=plans[s][key]
    p=root/f'{d}_{s}'/key
    p.mkdir()
    st=time.perf_counter()
    fit(z[r['cols']].T,y if r['target']=='M' else binary,*parts,s,p)
    save(p/'cost.json',dict(seconds=time.perf_counter()-st,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
    return job
if __name__=='__main__':
    for d in ('X','Edge'):
        jobs=[]
        for p in src.glob(d+'_*.json'):
            a=read(p)
            if a['method'] not in ('Global','Local') and any(z['balls']!=z['target'] for z in a['steps']):
                jobs.append((a['seed'],a['task'],a['method']))
        meta,x,y,g,splits=cohort(d)
        binary=(y>0).astype(int)
        plans=defaultdict(dict)
        for s in sorted({j[0] for j in jobs}):
            parts=[np.flatnonzero(splits[s]==i) for i in range(3)]
            z,q,names,_=encode(x,parts[0],meta['names'])
            records[s]=(z,np.ascontiguousarray(q),parts,names)
        with get_context('fork').Pool(2,maxtasksperchild=1) as pool:
            print(d,'strict',pool.map(repair_path,jobs),flush=True)
        while not all((main/f'{d}_{s}'/'plan.json').exists() for s in records):time.sleep(5)
        time.sleep(1)
        for s,t,m in jobs:
            stem=f'{d}_{s}'
            b=read(main/stem/'plan.json')['items']
            o=read(old/stem/'plan.json')['items']
            new=read(root/f'{stem}_{t}_{m}.json')
            for k in budgets:
                ix=new['cols'][:k]
                tag=t+'_'+'_'.join(map(str,sorted(ix)))
                r=plans[s].setdefault(tag,dict(target=t,cols=sorted(ix),uses=[]))
                r['uses'].append([m,ix])
                if tag in b:r['link']='main'
                elif tag in o:
                    r['cache']=o[tag]['cache'] if 'cache' in o[tag] else read(old/stem/tag/'result.json')
                    r['origin']='norm'
        for s,items in plans.items():
            p=root/f'{d}_{s}'
            p.mkdir()
            save(p/'plan.json',dict(ds=d,seed=s,names=records[s][-1],split=meta['splits'][str(s)]['sha256'],items=items))
        fresh=[(s,key) for s in plans for key,r in plans[s].items() if not ('link' in r or 'cache' in r)]
        with get_context('fork').Pool(4,maxtasksperchild=1) as pool:
            for job in pool.imap_unordered(evaluate_extra,fresh):print(d,job,flush=True)
        save(root/(d+'.done'),True)
        records.clear()
