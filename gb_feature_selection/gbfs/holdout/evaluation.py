"""Paired RF comparisons on independent train/validation/test groups."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import subprocess
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score, matthews_corrcoef
from gbfs.balls import BallTree
from .ranking import encode, rank, score, OPTIONS
from .cohort import SEEDS, SOURCES, OUT, file_hash
from .registry import check_partition, datasets

BUDGETS = (5,2,3,8,12)
DEPTHS = (20,None)


PACKAGE = Path(__file__).resolve().parents[1]
COUNTS_SOURCE = PACKAGE / "holdout" / "conditional_counts.cpp"


def source_hashes():
    """Include the compiled input and Python implementation with distinct relative keys."""
    paths = [*PACKAGE.rglob("*.py"), COUNTS_SOURCE]
    return {p.relative_to(PACKAGE.parent).as_posix(): file_hash(p) for p in sorted(paths)}


def write(path, obj):
    with path.open('x') as f:
        json.dump(obj,f,indent=2,allow_nan=False)


def choices(q, yt, names, lib):
    orders = {m:rank(q,yt,m,max(BUDGETS),lib)[0] for m in ('MI','CMIM')}
    for k in BUDGETS:
        ix = orders['CMIM'][:k-1]
        a = np.ascontiguousarray(q[ix].T,dtype=float)
        a /= np.maximum(1,a.max(0))
        tree = BallTree(**dict(OPTIONS,purity_mode='bic')).fit(a,yt)
        group = tree.predict(a)
        gain = score(q,yt,group,[None],ix,lib)
        ties = np.flatnonzero(gain>=gain.max()-1e-10)
        yield 'P1-BIC', k, ix+[int(ties[0])], dict(balls=int(tree.n_leaves),
            ties=len(ties),bits=float(gain.max()),stops=tree.stops)
        for m,order in orders.items():
            yield m,k,order[:k],{}
    yield 'All',len(names),list(range(len(names))),{}


def evaluate(root, ds, seed, task):
    path = root/ds
    dest = OUT/f'{ds}_{seed}_{task}'
    dest.mkdir()
    meta = json.loads((path/'registry.json').read_text())
    split = np.load(path/f'{seed}.npy')
    tr,va,te = [np.flatnonzero(split==i) for i in range(3)]
    y = np.load(path/'y.npy')
    if task=='binary':
        y = (y!=0).astype(np.int64)
    yt = y[tr]
    x = np.load(path/'data.npy',mmap_mode='r')
    z,q,names,params = encode(x,tr,meta['names'])
    lib = ctypes.CDLL(str((OUT/'counts.so').resolve()))
    lib.gains.restype = None
    plan = list(choices(np.ascontiguousarray(q),yt,names,lib))
    write(dest/'plan.json',dict(names=names,params=params,choices=plan,
          split=meta['splits'][str(seed)]['sha256'],depths=DEPTHS))
    cache = {}
    rows = []
    for method,k,ix,extra in plan:
        key = tuple(sorted(ix))
        assert len(set(ix))==k
        if key not in cache:
            a = z[list(key)].T
            train,valid = a[tr],a[va]
            best = -1
            scores = []
            for depth in DEPTHS:
                clf = RandomForestClassifier(n_estimators=64,random_state=seed,
                        max_depth=depth,class_weight='balanced',n_jobs=1).fit(train,yt)
                val = float(f1_score(y[va],clf.predict(valid),average='macro'))
                scores.append(val)
                if val>best:
                    best,model,chosen = val,clf,depth
            lock = dict(columns=list(key),validation=scores,depth=chosen,macro_f1_val=best)
            write(dest/f'lock_{len(cache)}.json',lock)
            pred = model.predict(a[te])
            truth = y[te]
            cm = confusion_matrix(truth,pred)
            cache[key] = dict(**lock,macro_f1=float(f1_score(truth,pred,average='macro')),
                accuracy=float((truth==pred).mean()),balanced_accuracy=float(
                np.mean(cm.diagonal()/cm.sum(1))),mcc=float(matthews_corrcoef(truth,pred)),
                cm=cm.tolist())
            del model,clf
        row = dict(dataset=ds,seed=seed,task=task,method=method,k=k,
                   fields=[names[j] for j in ix],**cache[key],**extra)
        write(dest/f'{method}_{k}.json',row)
        rows.append(row)
        print(ds,seed,task,method,k,round(row['macro_f1'],5),flush=True)
    return rows


def main(root):
    for ds in datasets():
        path = root/ds
        meta = json.loads((path/'registry.json').read_text())
        if ds=='Edge' and meta.get('categorical_policy')!='integer_decimal_v1':
            raise ValueError('Rebuild Edge groups with decimal-normalized categorical fields')
        assert meta['source']==SOURCES[ds][3] and meta['raw']==SOURCES[ds][1]
        for name,digest in meta['arrays'].items():
            assert file_hash(path/(name+'.npy'))==digest
        for seed in SEEDS:
            file = path/f'{seed}.npy'
            record = meta['splits'][str(seed)]
            assert file_hash(file)==record['sha256']
            assert check_partition(np.load(path/'y.npy'),np.load(file),
                [np.load(path/'groups.npy')]).tolist()==record['counts']
    subprocess.run(['g++','-O3','-shared','-fPIC',str(COUNTS_SOURCE),
                    '-o',str(OUT/'counts.so')],check=True)
    write(OUT/'protocol.json',dict(registry=str(root),seeds=SEEDS,primary=5,
          budgets=BUDGETS,depths=DEPTHS,trees=64,selection='per split validation macro-F1',
          options=OPTIONS,code=source_hashes()))
    jobs = [(ds,s,t) for t in ('multiclass','binary') for s in SEEDS for ds in datasets()]
    results = Parallel(n_jobs=int(os.environ.get('IFFS_HOLDOUT_JOBS','8')),batch_size=1)(
        delayed(evaluate)(root,*job) for job in jobs)
    export([r for rows in results for r in rows],datasets(),OUT)


def export(rows, selected, out):
    # All means every nonconstant training field. Its dimension can vary by seed.
    df = pd.DataFrame(rows)
    df['budget'] = [str(k) if m!='All' else 'all' for k,m in zip(df.k,df.method)]
    conditions = [('All','all')]+[(m,str(k)) for m in ('P1-BIC','MI','CMIM') for k in BUDGETS]
    expected = {(ds,t,s,m,b) for ds in selected for t in ('multiclass','binary')
                for s in SEEDS for m,b in conditions}
    actual = set(zip(df.dataset,df.task,df.seed,df.method,df.budget))
    if actual!=expected or len(df)!=len(expected):
        raise ValueError('Incomplete or duplicated paired conditions')
    group = df.groupby(['dataset','task','method','budget'])
    df.to_csv(out/'results.csv',index=False,mode='x')
    group[['macro_f1','accuracy','balanced_accuracy','mcc']].agg(['mean','std']).to_csv(out/'summary.csv',mode='x')
    write(out/'complete.json',dict(rows=len(df)))


def aggregate_only(root):
    rows = []
    for ds in datasets():
        for s in SEEDS:
            for task in ('multiclass','binary'):
                path = root/f'{ds}_{s}_{task}'
                for pattern in ('P1-BIC_*.json','MI_*.json','CMIM_*.json','All_*.json'):
                    for file in sorted(path.glob(pattern)):
                        r = json.loads(file.read_text())
                        assert (r['dataset'],r['seed'],r['task'])==(ds,s,task)
                        rows.append(r)
    export(rows,datasets(),OUT)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aggregate", action="store_true")
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    if args.aggregate:
        aggregate_only(args.root)
    else:
        main(args.root)


if __name__ == "__main__":
    cli()
