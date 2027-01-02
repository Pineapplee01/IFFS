"""Attack-only evaluation at secondary budgets. No changes to any selection."""
from scripts.hierarchy_eval import *
from multiprocessing import get_context
out=Path(os.environ['IFFS_OUT'])
def worker(job):
    s,i=job
    a,parts,plan=registry[s]
    item=plan['items'][i]
    p=out/f'{d}_{s}'/str(i)
    p.mkdir()
    fit(a[item['cols']].T,y,*parts,s,p)
    return d,s,i,len(item['cols'])

if __name__=='__main__':
    parent=Path(sys.argv[1])
    for d in sys.argv[2:]:
        while not (parent/'evaluation'/f'{d}_{SEEDS[-1]}'/'plan.json').exists():time.sleep(10)
        meta,x,y,g,splits=cohort(d)
        registry={}
        jobs=[]
        for s in SEEDS:
            folder=out/f'{d}_{s}'
            folder.mkdir()
            orig=read(parent/'evaluation'/folder.name/'plan.json')
            assert orig['split']==meta['splits'][str(s)]['sha256']
            z,_,names,_=encode(x,np.flatnonzero(splits[s]==0),meta['names'])
            assert names==orig['names']
            items=[dict(target='T',methods=v['methods'],cols=v['cols'],cached=None) for v in orig['items']
                   if v['target']=='M' and len(v['cols'])!=5]
            plan=dict(split=orig['split'],items=items)
            save(folder/'plan.json',plan)
            registry[s]=(z,[np.flatnonzero((splits[s]==i)&(y>0)) for i in range(3)],plan)
            jobs.extend((s,i) for i in range(len(items)))
        print('planned',d,len(jobs),flush=True)
        with get_context('fork').Pool(8,maxtasksperchild=4) as pool:
            for item in pool.imap_unordered(worker,jobs):print('fit',item,flush=True)
        save(out/(d+'.done'),True)
        del registry,x
