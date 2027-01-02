"""Evaluate extra budgets and match natural subset cardinality without inspecting test scores."""
import ast, json, time, traceback, resource, sys
from pathlib import Path
from multiprocessing import get_context
from scripts.compare import OUT, dump, fit, get_data, jobs
from scripts.compare_rank import choose
from gbfs.holdout.reliable_run import reference
import numpy as np

def evaluate(job):
    ds,s,t,m,k=job
    dest=OUT/f'{ds}_{s}_{t}_{m}-{k}'
    dest.mkdir()
    try:
        tr,va,te,y,z,q,names,_=get_data(ds,s,t)
        A=z[:,tr].T.copy()
        yt=y[tr]
        start=time.perf_counter()
        cpu=time.process_time()
        cols,trace=choose(f'{m}-{k}',A,yt,q,ds,s,tr)
        r=dict(ds=ds,seed=s,task=t,method=m,seconds=time.perf_counter()-start,
               cpu=time.process_time()-cpu,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               k=len(cols),fields=[names[j] for j in cols],trace=trace,d=len(names),n=len(tr))
        assert len(set(cols))==len(cols)==k
        cols=sorted(map(int,cols))
        dump(dest/'selection.json',r)
        for old in reference(ds,s,t).values():
            if ast.literal_eval(old['columns'])==cols:
                assert sorted(ast.literal_eval(old['fields']))==sorted(r['fields'])
                r.update(cols=cols,depth=int(float(old['depth'])) if old['depth'] else None,
                         validation=ast.literal_eval(old['validation']),val=float(old['macro_f1_val']),
                         f1=float(old['macro_f1']),cm=ast.literal_eval(old['cm']),accuracy=float(old['accuracy']),
                         mcc=float(old['mcc']),balanced=float(old['balanced_accuracy']),reuse=old['method'])
                break
        else:
            r.update(fit(z[cols].T,y,tr,va,te,s,dest,cols,None)[0])
        dump(dest/'metrics.json',r)
        return dest.name
    except Exception:
        (dest/'error.txt').write_text(traceback.format_exc())
        return dest.name+' FAILED '+traceback.format_exc()[-250:]

if __name__=='__main__':
    mode=sys.argv[1]
    with get_context('fork').Pool(int(sys.argv[2]),maxtasksperchild=1) as pool:
        if mode=='extra':
            work=[(*job,m,k) for k in (12,8,3,2) for job in jobs() for m in ('Stop','mRMR','JMI')]
            for msg in pool.imap_unordered(evaluate,work):
                print(msg,flush=True)
        else:
            seen=set()
            pending=[]
            while len(seen)<80:
                for folder in sys.argv[3:]:
                    for p in Path(folder).glob('*/selection.json'):
                        if p in seen: continue
                        try: row=json.loads(p.read_text())
                        except json.JSONDecodeError: continue
                        seen.add(p)
                        k=row['k']
                        if k not in (0,2,3,5,8,12):
                            job=(row['ds'],row['seed'],row['task'],'Stop',k)
                            if job not in pending:
                                pending.append(job)
                                pool.apply_async(evaluate,(job,),callback=lambda msg:print(msg,flush=True))
                print('observed',len(seen),'queued',len(pending),flush=True)
                if len(seen)<80:
                    if (OUT/'close').exists(): break
                    time.sleep(40)
            pool.close()
            pool.join()
