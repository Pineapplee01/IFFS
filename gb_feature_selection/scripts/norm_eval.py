"""Lock field sets, deduplicate exact fits, verify confusion matrices before reuse."""
import os,sys,time,resource
from multiprocessing import get_context
from scripts.hierarchy_eval import fit,cohort,encode,np,read,save,Path,SEEDS,budgets,loadcsv
from gbfs.holdout.normalized import MODES
root=Path(os.environ['IFFS_OUT'])
src=Path(sys.argv[1])
history=read(Path('history.json'))
records={}
def prep(s):
    stem=f'{ds}_{s}'
    dest=root/stem
    dest.mkdir()
    a=history[stem]
    tr,va,te=parts=[np.flatnonzero(splits[s]==i) for i in range(3)]
    z,q,names,_=encode(x,tr,meta['names'])
    assert names==a['names'] and a['split']==meta['splits'][str(s)]['sha256']
    choices=a['choices'].copy()
    for p in sorted((src/'paths').glob(stem+'_*.json')):
        r=read(p)
        assert r['split']==a['split'] and r['names']==names
        m=r['mode']
        label=m if '_' in m else ('B' if m=='B' else 'M')+'_'+m
        for k in budgets:
            if len(r['cols'])<k:continue
            key=label+'_'+str(k)
            ix=r['cols'][:k]
            if key in choices:assert sorted(choices[key])==sorted(ix),(stem,key,choices[key],ix)
            choices[key]=ix
    for r in loadcsv(Path('forward.csv')):
        if r['dataset']==ds and r['method']=='Rebuild' and int(r['seed'])==s:
            assert r['split_sha']==a['split']
            choices[r['task'][0].upper()+'_Rebuild_'+r['k']]=[names.index(f) for f in r['fields'].split(' | ')]
    items={}
    for label,ix in choices.items():
        t,m,k=label.split('_')
        assert len(ix)==len(set(ix))==int(k)
        if not ix or m=='FSNID5':continue
        targets=t if m in ('GBDH','GBNRS','FSNID','All') else 'BM'
        for task in targets:
            tag=task+'_'+'_'.join(map(str,sorted(ix)))
            row=items.setdefault(tag,dict(cols=sorted(ix),methods=[],target=task))
            row['methods'].append([t,m,ix])
            if tag in a['cache']:
                c=a['cache'][tag]
                assert c['depth']==[20,None][int(np.argmax(c['validation']))]
                row['cache']=c
    save(dest/'plan.json',dict(ds=ds,seed=s,names=names,split=a['split'],items=items))
    records[s]=(z,parts,items,dest)
def worker(job):
    s,key=job
    z,parts,items,dest=records[s]
    r=items[key]
    p=dest/key
    p.mkdir()
    st=time.perf_counter()
    fit(z[r['cols']].T,bin_y if r['target']=='B' else y,*parts,s,p)
    save(p/'cost.json',dict(seconds=time.perf_counter()-st,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    return s,key
if __name__=='__main__':
    for ds in ('X','Edge'):
        while not (src/(ds+'.done')).exists():time.sleep(5)
        meta,x,y,g,splits=cohort(ds)
        bin_y=(y>0).astype(int)
        for s in SEEDS:prep(s)
        jobs=[(s,key) for s,(_,_,items,_) in records.items() for key,r in items.items() if 'cache' not in r]
        def order(job):
            s,key=job
            r=records[s][2][key]
            k=len(r['cols'])
            return (not any(m in MODES for t,m,i in r['methods']), (5,8,12,2,3).index(k),s)
        jobs.sort(key=order)
        print(ds,'fits',len(jobs),'cached',sum(len(x[2]) for x in records.values())-len(jobs),flush=True)
        with get_context('fork').Pool(24,maxtasksperchild=3) as pool:
            for i,r in enumerate(pool.imap_unordered(worker,jobs)):print(ds,i+1,r,flush=True)
        save(root/(ds+'.done'),True)
        records.clear()
