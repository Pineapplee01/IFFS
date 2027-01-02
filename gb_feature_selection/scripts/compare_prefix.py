"""Post hoc budget diagnostic. No test metric participates in choosing the deletion prefix."""
import json, re, sys, time
from multiprocessing import get_context
from pathlib import Path
from scripts.compare import OUT, dump, fit, get_data

def replay(p):
    r=json.loads(p.read_text())
    assert r['method']=='FSNID'
    ds,s,t=r['ds'],r['seed'],r['task']
    tr,va,te,y,z,q,names,_=get_data(ds,s,t)
    keep=list(range(len(names)))
    actions=re.findall(r'Feature (\d+) (included|excluded):',(p.parent/'trace.log').read_text())
    assert sorted(int(a) for a,b in actions)==keep
    chosen=None
    for step,(a,b) in enumerate(actions,1):
        if b=='excluded':keep.remove(int(a))
        if len(keep)==5 and chosen is None:
            chosen=keep.copy()
            count=step
    assert [names[i] for i in keep]==r['fields']
    if chosen is None:return p.parent.name+' never reached five'
    dest=OUT/f'{ds}_{s}_{t}_FSNID5'
    dest.mkdir()
    row=dict(ds=ds,seed=s,task=t,method='FSNID5',k=5,fields=[names[i] for i in chosen],
             d=len(names),n=len(tr),trace=dict(step=count,epochs=r['trace']['epochs']))
    dump(dest/'selection.json',row)
    row.update(fit(z[chosen].T,y,tr,va,te,s,dest,chosen,None)[0])
    dump(dest/'metrics.json',row)
    return dest.name

if __name__=='__main__':
    seen=set()
    with get_context('fork').Pool(3,maxtasksperchild=1) as pool:
        futures=[]
        while len(seen)<20:
            for p in Path(sys.argv[2]).glob('*/selection.json'):
                if p not in seen and time.time()-p.stat().st_mtime>2:
                    futures.append(pool.apply_async(replay,(p,),callback=lambda m:print(m,flush=True)))
                    seen.add(p)
            if len(seen)<20:
                if (OUT/'close').exists(): break
                time.sleep(30)
        for f in futures:f.get()
