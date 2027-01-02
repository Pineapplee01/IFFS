"""Exploratory evaluation of terminal merging alone at the four secondary budgets."""
import ast
import ctypes
import os
import json
from pathlib import Path
import sys
import numpy as np
from joblib import Parallel,delayed
from .reliable_run import jobs, get_data, source, reference, score, OPTIONS
from .reliability import CheckedTree, halves
from .reliable_eval import fit
from .evaluation import write
from .cohort import file_hash


def worker(root,dest,ds,s,task):
    key = f'{ds}_{s}_{task}'
    run = dest/key
    run.mkdir()
    plan = json.loads((root/key/'locked.json').read_text())
    assert plan['split']==file_hash(source(ds)/f'{s}.npy')
    tr,va,te,y,z,q,names,params = get_data(ds,s,task)
    assert names==plan['names']
    yt = y[tr]
    half = halves(np.load(source(ds)/'groups.npy')[tr],s+71000)
    lib = ctypes.CDLL(str((root/'counts.so').resolve()))
    lib.gains.restype = None
    previous = reference(ds,s,task)
    decisions = []
    for item in plan['plan']:
        if item['method']!='Reliable':
            continue
        k = item['k']
        ix = [names.index(f) for f in item['fields'][:-1]]
        a = np.ascontiguousarray(q[ix].T,dtype=float)
        a /= np.maximum(1,a.max(0))
        tree = CheckedTree(**dict(OPTIONS,purity_mode='bic')).fit_checked(a,yt,half,'terminal')
        g = tree.predict(a)
        raw = score(q,yt,g,[None],ix,lib)
        assert tree.n_leaves==item['balls'] and abs(raw[item['j']]-item['raw'])<1e-9
        j = int(np.flatnonzero(raw>=raw.max()-1e-10)[0])
        if k==5:
            assert j==next(p['j'] for p in plan['plan'] if p['method']=='Stop')
            continue
        decisions.append(dict(k=k,fields=item['fields'][:-1]+[names[j]],cols=sorted(ix+[j]),
                              raw=float(raw[j]),balls=tree.n_leaves,merged=len(tree.merge)))
    write(run/'choices.json',decisions)
    for d in decisions:
        k = d['k']
        if d['fields']==next(p['fields'] for p in plan['plan'] if p['k']==k and p['method']=='Reliable'):
            d['reuse']='Reliable'
        else:
            ref = next((r for r in previous.values() if ast.literal_eval(r['columns'])==d['cols']),None)
            if ref:
                d.update(reuse=ref['method'],cm=ast.literal_eval(ref['cm']),f1=float(ref['macro_f1']),
                         val=float(ref['macro_f1_val']),validation=ast.literal_eval(ref['validation']))
            else:
                result,*_ = fit(z[d['cols']].T,y,tr,va,te,s,run,d['cols'],None)
                d.update(reuse='new',**result)
        write(run/f'Stop_{k}.json',d)
        print(key,k,d['reuse'],flush=True)


if __name__=='__main__':
    root,dest = map(Path,sys.argv[1:3])
    dest.mkdir()
    verified = json.loads((root/'sealed.json').read_text())
    for file,h in verified.items():
        assert file_hash(root/file)==h
    Parallel(n_jobs=int(os.getenv('IFFS_JOBS','3')),batch_size=1)(delayed(worker)(root,dest,*job) for job in jobs())
    write(dest/'done.json',dict(rows=80))
