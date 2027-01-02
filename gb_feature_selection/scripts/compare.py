"""New comparisons under the frozen registry. Run via run_a100.sh --compare."""
import os, sys, time, resource, json, traceback, multiprocessing as mp
from pathlib import Path
import numpy as np
from gbfs.holdout.reliable_run import jobs, get_data, OUT, file_hash
from gbfs.holdout.reliable_eval import fit
from scripts.natural_cv import sfs, reduce_nrs, hypergraph

def load_author():
    import torch
    torch.set_num_threads(1)
    base=Path('verified/comparison_q3tI8D3T')
    ns={'device':'cpu'}
    for name,sha in [('mine','3a3f526a67f2eb83fbe010ae93808e62695642fbc97c6c0458e8d11c7906cdbd'),
                     ('fsnid_fs','2a927066096c260ad97d2060e98f8891f2d1afb1c4ae6e00b96e3bc5bb7dcdcc')]:
        p=base/(name+'.py')
        assert file_hash(p)==sha
        src=p.read_text()
        # Only load the author's tabular path without unrelated sequence dependencies.
        part=src[src.index('class mine_fa:'):src.index('class mine_td:')] if name=='mine' else src[src.index('class fsnid_selection:'):]
        exec('import torch, numpy as np, torch.nn as nn, torch.optim as optim, math\n'+part,ns)
    return ns['fsnid_selection']

def dump(p,obj):
    with p.open('x') as f:
        json.dump(obj,f,default=lambda a:np.asarray(a).tolist(),allow_nan=False)

def worker(job):
    ds,s,t,m=job
    key=f'{ds}_{s}_{t}_{m}'
    dest=OUT/key
    dest.mkdir()
    try:
        tr,va,te,y,z,q,names,_=get_data(ds,s,t)
        A=z[:,tr].T.copy()
        yt=y[tr]
        np.random.seed(s)
        if m=='FSNID':
            import torch
            torch.manual_seed(s)
        start=time.perf_counter()
        cpu=time.process_time()
        if m=='FSNID':
            epochs={'Edge':6,'X':1}[ds]
            with (dest/'trace.log').open('x') as f:
                from contextlib import redirect_stdout
                with redirect_stdout(f):
                    alg=author(A,yt,num_iterations=epochs,model_type='MLP')
                    cols=alg.run_main()
            trace=dict(epochs=epochs,steps=epochs*(len(tr)//512),threshold=alg.nm_upper_bound)
        elif m in ('GBNRS','SFS','GBDH'):
            cols,trace={'GBNRS':reduce_nrs,'SFS':sfs,'GBDH':hypergraph}[m](A,yt)
        else:
            from scripts.compare_rank import choose
            cols,trace=choose(m,A,yt,q,ds,s,tr)
        r=dict(ds=ds,seed=s,task=t,method=m,seconds=time.perf_counter()-start,
               cpu=time.process_time()-cpu,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               k=len(cols),fields=[names[j] for j in cols],trace=trace,d=len(names),n=len(tr))
        assert len(set(cols))==len(cols) and all(0<=i<len(names) for i in cols)
        dump(dest/'selection.json',r)
        print(key,'selected',len(cols),round(r['seconds'],2),flush=True)
        if cols:
            cols=sorted(map(int,cols))
            r.update(fit(z[cols].T,y,tr,va,te,s,dest,cols,None)[0])
        dump(dest/'metrics.json',r)
        return key
    except Exception:
        (dest/'error.txt').write_text(traceback.format_exc())
        return key+' FAILED '+traceback.format_exc()[-250:]

if __name__=='__main__':
    methods=sys.argv[1].split(',')
    if 'FSNID' in methods:
        author=load_author()
    if len(sys.argv)>3:
        todo=json.loads(Path(sys.argv[3]).read_text())
    else:
        todo=[(*job,m) for task in ('multiclass','binary') for m in methods for job in jobs() if job[2]==task]
    with mp.get_context('fork').Pool(int(sys.argv[2]),maxtasksperchild=1) as pool:
        for message in pool.imap_unordered(worker,todo):
            print(message,flush=True)
