"""Paired P1 mechanism ablations using pre-registered whole-group holdouts."""
import ast
import csv
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from gbfs.balls import BallTree
from gbfs.information import global_bins
from .ranking import encode, rank, score, OPTIONS
from .registry import check_partition
from .cohort import SEEDS, SOURCES, OUT, CATS, file_hash
from .evaluation import BUDGETS, COUNTS_SOURCE, write
from .reliability import halves, contributions, CheckedTree, reliable_scores

REF = Path('verified/holdout_20270101_212325')
RUN = {'Edge':'holdout_20270101_213437_2301239','X':'holdout_20270101_212325_2278789'}


def source(ds):
    return Path(os.environ['IFFS_REGISTRIES'])/RUN[ds]/ds


def verify(ds):
    path = source(ds)
    meta = json.loads((REF/(ds+'.json')).read_text())
    assert meta == json.loads((path/'registry.json').read_text())
    assert meta['source']==SOURCES[ds][3] and meta['raw']==SOURCES[ds][1]
    assert meta['raw']==meta['duplicates']+meta['kept']
    assert file_hash(path.parents[3]/'datasets'/SOURCES[ds][0])==meta['source']
    for name,digest in meta['arrays'].items():
        assert file_hash(path/(name+'.npy'))==digest
    for s in SEEDS:
        rec = meta['splits'][str(s)]
        f = path/f'{s}.npy'
        assert file_hash(f)==rec['sha256']
        assert check_partition(np.load(path/'y.npy'),np.load(f),
                               [np.load(path/'groups.npy')]).tolist()==rec['counts']
    return meta


def get_data(ds,s,task):
    path = source(ds)
    meta = json.loads((path/'registry.json').read_text())
    split = np.load(path/f'{s}.npy')
    tr,va,te = [np.flatnonzero(split==i) for i in range(3)]
    y = np.load(path/'y.npy').astype(np.int64)
    if task=='binary':
        y = (y!=0).astype(np.int64)
    data = np.load(path/'data.npy',mmap_mode='r')
    z,q,names,params = encode(data,tr,meta['names'])
    return tr,va,te,y,z,np.ascontiguousarray(q),names,params


def test_codes(ds,tr,te,q,names,params):
    data = np.load(source(ds)/'data.npy',mmap_mode='r')
    raw = json.loads((source(ds)/'registry.json').read_text())['names']
    out = []
    for j,name in enumerate(names):
        col = data[raw.index(name)]
        a,b = col[tr],col[te]
        if name in CATS:
            known = a[np.isfinite(a)].astype(int)
            fill = np.bincount(known).argmax()
            v = pd.Index(np.unique(known)).get_indexer(np.where(np.isfinite(b),b,fill).astype(int))
        else:
            a,b = [np.where(np.isfinite(v),v,params[name]['median']) for v in (a,b)]
            codes,cuts = global_bins(a[:,None],return_cuts=True)
            if np.ptp(codes):
                assert np.array_equal(codes.ravel(),q[j])
                v = np.searchsorted(cuts[0],b)
            else:
                v = (b>params[name]['min']).astype(int)
        out.append(v)
    return np.array(out,dtype=np.int16)


def reference(ds,s,task):
    with (REF/'results.csv').open() as f:
        return {(r['method'],int(r['k'])):r for r in csv.DictReader(f)
                if r['dataset']==ds and int(r['seed'])==s and r['task']==task}


def select(ds,s,task):
    start = perf_counter()
    dest = OUT/f'{ds}_{s}_{task}'
    dest.mkdir()
    tr,va,te,y,z,q,names,params = get_data(ds,s,task)
    del z
    yt = y[tr]
    groups = np.load(source(ds)/'groups.npy')[tr].astype(np.int64)
    half = halves(groups,s+71000)
    lib = ctypes.CDLL(str((OUT/'counts.so').resolve()))
    lib.gains.restype = None
    old = reference(ds,s,task)
    order = rank(q,yt,'CMIM',max(BUDGETS),lib)[0]
    bins = test_codes(ds,tr,te,q,names,params)
    plans = []
    routes = {}
    for k in BUDGETS:
        ix = order[:k-1]
        prefix = [names[j] for j in ix]
        assert prefix+[names[order[k-1]]]==ast.literal_eval(old['CMIM',k]['fields'])
        a = np.ascontiguousarray(q[ix].T,dtype=float)
        scale = np.maximum(1,a.max(0))
        a /= scale
        b = np.ascontiguousarray(bins[ix].T,dtype=float)/scale
        for stage in (['P1','Generate','Stop'] if k==5 else ['P1','Stop']):
            opts = dict(OPTIONS,purity_mode='bic')
            if stage=='P1':
                tree = BallTree(**opts).fit(a,yt)
            else:
                tree = CheckedTree(**opts).fit_checked(a,yt,half,'terminal' if stage=='Stop' else None)
            g = tree.predict(a)
            m = tree.n_leaves
            assert len(np.bincount(g))==m and np.bincount(g).min()>=32
            assert sum(tree.stops.values())==m+len(getattr(tree,'merge',{}))
            if k==5:
                routes[stage] = tree.predict(b).astype(np.int32)
            raw = score(q,yt,g,[None],ix,lib)
            if stage=='Stop' or (stage=='P1' and k==5):
                safe,ev = reliable_scores(q,yt,g,ix,half,groups)
            methods = [(stage,raw)]
            if stage=='Stop':
                methods.append(('Reliable',safe))
            if stage=='P1' and k==5:
                methods.append(('ScoreOnly',safe))
            for method,vals in methods:
                if k!=5 and method=='Stop':
                    continue
                ties = np.flatnonzero(vals>=vals.max()-1e-10)
                fallback = bool(vals is not raw and vals.max()<=1e-10)
                j = order[k-1] if fallback else int(ties[0])
                if method=='P1':
                    r = old['P1-BIC',k]
                    assert prefix+[names[j]]==ast.literal_eval(r['fields'])
                    assert m==int(float(r['balls'])) and abs(raw[j]-float(r['bits']))<1e-8
                item = dict(method=method,k=k,stage=stage,fields=prefix+[names[j]],j=j,cols=sorted(ix+[j]),
                            balls=m,axes=getattr(tree,'axes',0),merged=len(getattr(tree,'merge',{})),
                            stops=tree.stops,ties=len(ties),
                            score=float(vals[j]),raw=float(raw[j]),fallback=fallback)
                if k==5:
                    bits = contributions(g,q[j],yt,m)
                    assert abs(bits.sum()-raw[j])<1e-8
                    pair = contributions(g,q[j],yt,m,half)
                    weights = bits if vals is raw else ev[j][0]
                    assert abs(weights.sum()-vals[j])<1e-8
                    if stage!='Generate':
                        item['effective_groups']=ev[j][1].tolist()
                    item.update(support=np.bincount(g).tolist(),weights=weights.tolist(),
                                plug_in=bits.tolist(),directions=pair.tolist(),
                                rivals={names[i]:[float(raw[i]),float(safe[i])] for i in range(len(q))
                                        if i not in ix} if stage!='Generate' else {})
                plans.append(item)
    np.savez_compressed(dest/'routes.npz',row=te,**routes)
    write(dest/'locked.json',dict(names=names,plan=plans,seconds=perf_counter()-start,
         split=file_hash(source(ds)/f'{s}.npy'),halves=np.bincount(half).tolist()))
    print('locked',ds,s,task,round(perf_counter()-start,1),flush=True)


def jobs():
    return [(ds,s,t) for t in ('multiclass','binary') for s in SEEDS for ds in ('Edge','X')]


def main():
    for ds in RUN:
        verify(ds)
        print('verified',ds,flush=True)
    subprocess.run(['g++','-O3','-shared','-fPIC',str(COUNTS_SOURCE),'-o',str(OUT/'counts.so')],check=True)
    Parallel(n_jobs=int(os.getenv('IFFS_JOBS','6')),batch_size=1)(
        delayed(select)(*job) for job in jobs())
    write(OUT/'sealed.json',{p.parent.name+'/'+p.name:file_hash(p) for pat in ('*/locked.json','*/routes.npz')
                            for p in OUT.glob(pat)})


if __name__=='__main__':
    main()
