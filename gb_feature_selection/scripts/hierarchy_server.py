"""Shared read-only training representations on Linux, low-priority bounded workers."""
import os,sys
from multiprocessing import get_context
from scripts.hierarchy_eval import *
from scripts.hierarchy_select import select_one
root=Path(os.environ['IFFS_OUT'])
paths=root/'paths'
out=root/'evaluation'
def select(s):
    select_one(d,s,data,paths)
    return s
def prep(s):
    meta,x,y,_,splits=data
    tr,va,te=ix=[np.flatnonzero(splits[s]==i) for i in range(3)]
    z,_,names,_=encode(x,tr,meta['names'])
    plan=prepare(root,d,s)
    assert names==plan['names'] and plan['split']==meta['splits'][str(s)]['sha256']
    dest=out/f'{d}_{s}'
    dest.mkdir()
    save(dest/'plan.json',plan)
    src={'B':((y>0).astype(np.int64),ix),'M':(y,ix),'T':(y,[i[y[i]>0] for i in ix])}
    records[s]=(z,src,plan,dest)
def worker(job):
    s,i=job
    z,src,plan,dest=records[s]
    if i<0:
        path=read(paths/f'{d}_{s}.json')
        cols=sorted(path['paths']['M']['cols'][:5])
        p=dest/'check'
        t='M'
    else:
        entry=plan['items'][i]
        cols=entry['cols']
        t=entry['target']
        p=dest/str(i)
    p.mkdir()
    label,parts=src[t]
    fit(z[cols].T,label,*parts,s,p)
    if i<0:
        prev=base/f'{d}_{s}'
        prior,=[r for r in map(read,prev.glob('*/result.json')) if 'M' in r['methods'] and r['task']=='M']
        check=read(p/'result.json')
        assert check['cm']==prior['cm'] and np.allclose(check['validation'],prior['validation'])
    return d,s,i,t,len(cols)
if __name__=='__main__':
    paths.mkdir()
    out.mkdir()
    for d in sys.argv[1:]:
        data=cohort(d)
        print('verified',d,len(data[2]),flush=True)
        with get_context('fork').Pool(5) as pool:pool.map(select,SEEDS)
        save(paths/(d+'.done'),list(SEEDS))
        records={}
        for s in SEEDS:prep(s)
        jobs=[(s,i) for s in SEEDS for i,r in enumerate(records[s][2]['items']) if not r['cached']]
        jobs.sort(key=lambda j:((5,8,12,2,3).index(len(records[j[0]][2]['items'][j[1]]['cols'])),j[1]))
        print('planned',len(jobs),flush=True)
        with get_context('fork').Pool(16,maxtasksperchild=4) as pool:
            print(pool.map(worker,[(s,-1) for s in SEEDS]),flush=True)
            for j in pool.imap_unordered(worker,jobs):print('fit',j,flush=True)
        for s in SEEDS:save(records[s][3]/'done.json',True)
        del data,records
