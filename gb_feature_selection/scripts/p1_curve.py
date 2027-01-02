"""Whole-group nested P1 curves on frozen safe_full folds. No test labels in selection."""
import argparse
import ctypes
import hashlib
import itertools
import json
import os
import platform
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import log_loss
from sklearn.tree import DecisionTreeClassifier

from gbfs.balls import BallTree
from gbfs.information import conditional_entropy, global_bins
from gbfs.reporting import assess
from scripts.full_data import SOURCES
from scripts.industrial_cv3 import OPTIONS
from scripts.safe_rank import encode, rank, score
from scripts.safe_registry import CATS, SEEDS

ROOT = Path(os.environ.get("P1_SOURCE", "runs/full3_20261231_001413_1277185"))
OUT = Path(os.environ.get("IFFS_OUT", "runs/p1"))
BUDGETS = (5, 8, 12)
SCALES = (1, 3, 10, 30, 100)
METHODS = ("prefix", "CMIM", "joint", "GB", "GB_min", "KM", "Tree")
PATHS = ("refit", "locked")
TRIALS = 24
TOL = 1e-10


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
    return h.hexdigest()


def kernel():
    handle = ctypes.CDLL(str((OUT / "counts.so").resolve()))
    handle.gains.restype = None
    return handle


def nested(y, group, seed, trials=TRIALS):
    """Random whole-group packs, nested by construction. No rare-class retry."""
    ids, inv, sizes = np.unique(group, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    entered = np.full(len(ids), 100, dtype=np.int16)
    rng = np.random.default_rng(seed)
    target = np.bincount(y) / len(y)
    for p in SCALES[:-1]:
        budget = int(round(len(y) * p / 100))
        prev = entered < p
        room = budget - int(sizes[prev].sum())
        pool = np.flatnonzero(~prev & (sizes <= room))
        best = None
        for _ in range(trials):
            order = rng.permutation(pool)
            cap = room
            choice = []
            # Take a prefix, then skip groups that cannot fit the residual.
            while cap and len(order):
                c = np.cumsum(sizes[order])
                end = int(np.searchsorted(c, cap, side="right"))
                if end:
                    choice.append(order[:end])
                    cap -= int(c[end - 1])
                if cap == 0 or end == len(order):
                    break
                order = order[end + 1:]
                order = order[sizes[order] <= cap]
            chosen = prev.copy()
            for chunk in choice:
                chosen[chunk] = True
            yy = y[chosen[inv]]
            if not len(yy):
                raise ValueError(f"No whole group fits {p}%")
            tv = np.abs(np.bincount(yy, minlength=len(target))/len(yy) - target).sum()/2
            if best is None or (cap, tv) < best[:2]:
                best = (cap, tv, chosen)
        entered[best[2] & ~prev] = p
    return ids, entered, entered[inv]


def sample_fold(ds, seed, fold):
    key = f"{seed}_{fold}"
    d = ROOT / ds
    dest = OUT / ds / key
    dest.mkdir(parents=True, exist_ok=True)
    meta = read(d / "registry.json")
    y, groups, split = (np.load(d / (n+".npy")) for n in ("y", "groups", key))
    dev, test = np.flatnonzero(split != 2), np.flatnonzero(split == 2)
    assert len(y) == len(split) == len(groups) == SOURCES[ds][1] == meta['n']
    assert meta['sha256'] == SOURCES[ds][3]
    assert not np.intersect1d(groups[dev], groups[test]).size
    sample_seed = seed * 100 + fold + (10 if ds == 'Edge' else 0)
    ids, entry, level = nested(y[dev], groups[dev], sample_seed)
    np.savez(dest/'sampling.npz', ids=ids, entry=entry, dev=dev, level=level, test=test)
    all_dev = np.bincount(y[dev], minlength=len(meta["labels"]))
    rare = 1 + np.argsort(all_dev[1:], kind="stable")[:3]
    samples = []
    for p in SCALES:
        rows = dev[level <= p]
        tab = np.bincount(y[rows], minlength=len(all_dev))
        samples.append(dict(p=p, n=len(rows), groups=int((entry <= p).sum()),
                            actual=100*len(rows)/len(dev), missing=int((tab==0).sum()),
                            tv=float(np.abs(tab/len(rows)-all_dev/len(dev)).sum()/2),
                            counts=tab.tolist()))
    save(dest/'sample.json',dict(ds=ds, seed=seed, fold=fold, sample_seed=sample_seed,
         dev=len(dev), test=len(test), labels=meta["labels"], rare=rare.tolist(),
         test_counts=np.bincount(y[test],minlength=len(all_dev)).tolist(),
         group_max=int(np.unique(groups[dev], return_counts=True)[1].max()),
         split_sha256=sha(d/(key+'.npy')), indices_sha256=sha(dest/'sampling.npz'), samples=samples))
    print("sample", ds, key, [a["missing"] for a in samples], flush=True)


def indices(dest, p):
    with np.load(dest/'sampling.npz') as a:
        return a['dev'][a['level'] <= p], a['test']


def heldout_codes(x, tr, te, raw_names, names, params, q):
    """Use the fitted training dictionary/cuts. -1 denotes an unseen category."""
    result = []
    for i, name in enumerate(names):
        col = x[raw_names.index(name)]
        a, b = col[tr], col[te]
        stats = params[name]
        if name in CATS:
            known = np.unique(a[np.isfinite(a)]).astype(int)
            test = pd.Index(known).get_indexer(np.where(np.isfinite(b), b, stats['mode']).astype(int))
            assert np.array_equal(pd.Index(known).get_indexer(
                np.where(np.isfinite(a),a,stats['mode']).astype(int)), q[i])
        else:
            a = np.where(np.isfinite(a), a, stats["median"])
            b = np.where(np.isfinite(b), b, stats["median"])
            code, edges = global_bins(a[:,None], return_cuts=True)
            if np.ptp(code):
                assert np.array_equal(code.ravel(), q[i])
                test = np.searchsorted(edges[0], b)
            else:
                assert np.array_equal((a>stats['min']).astype(int), q[i])
                test = (b>stats['min']).astype(int)
        result.append(test.astype(np.int16))
    return np.stack(result)


def prepare(ds, key, p):
    start = perf_counter()
    dest = OUT / ds / key
    path = dest / str(p)
    path.mkdir(exist_ok=True)
    d = ROOT/ds
    raw_names = read(d/'registry.json')['names']
    tr,te = indices(dest,p)
    data = np.load(d/"data.npy",mmap_mode='r')
    y = np.load(d/"y.npy")[tr]
    # Restrict preprocessing to fit + test rows, so unused development rows
    # do not contribute to any learned quantities. Train order equals safe_full.
    joined = np.r_[tr,te]
    subset = data[:,joined].copy(order='C')
    z, q, names, params = encode(subset, np.arange(len(tr)), raw_names)
    del subset
    q = np.ascontiguousarray(q)
    for name in names:
        if name in CATS:
            a = data[raw_names.index(name),tr]
            params[name]['mode'] = int(np.bincount(a[np.isfinite(a)].astype(int)).argmax())
    testq = heldout_codes(data,tr,te,raw_names,names,params,q)
    if p == 100:
        frozen = read(d/f'{key}_ranks.json')['refit']
        assert names == frozen['names']
        assert np.array_equal(z,np.load(d/f'{key}_refit.npy',mmap_mode='r')[:,joined])
    else:
        np.save(path/'z',z)
    np.save(path/'q',q)
    np.save(path/'testq',testq)
    del z
    begin = perf_counter()
    order, trace = rank(None,q,y,'CMIM',min(len(names),max(BUDGETS)),kernel())
    elapsed = perf_counter() - begin
    if p == 100:
        assert order == frozen['ranks']['CMIM']['order'][:len(order)]
    save(path/"fit.json",dict(names=names, params=params, order=[names[i] for i in order],
         trace=trace, cmim_seconds=elapsed, total_seconds=perf_counter()-start))
    print("fit",ds,key,p,len(names),flush=True)


def route_joint(q, test):
    """Construct dense training joint ids and route test rows via train vocabulary."""
    g = np.zeros(q.shape[1],dtype=np.int64)
    gt = np.zeros(test.shape[1],dtype=np.int64)
    for j in range(len(q)):
        g,gt = refine(g,gt,q[j],test[j])
    return g,gt


def refine(g, gt, a, at):
    radix = int(a.max()) + 1
    codes, lookup = pd.factorize(g.astype(np.int64)*radix + a)
    idx = pd.Index(lookup).get_indexer(gt.astype(np.int64)*radix + at)
    idx[(gt<0) | (at<0) | (at>=radix)] = -1
    return codes.astype(np.int64),idx.astype(np.int64)


def profile(g, gt, y):
    counts = np.bincount(g)
    n = counts[counts>0]
    pct = np.percentile(n,[0,10,50,90,100])
    return dict(groups=len(n),singletons=int((n==1).sum()),singleton_frac=float((n==1).mean()),
                small_frac=float((n<5).mean()),small_mass=float(n[n<5].sum()/len(y)),
                unseen=float((gt<0).mean()),h_y=conditional_entropy(y,g,int(y.max()+1)),
                **dict(zip(('minimum','p10','median','p90','maximum'),pct.tolist())))


def aligned_proba(prob, labels, c):
    out = np.zeros((len(prob), c), dtype=float)
    out[:,labels] = prob
    return out


def make_prefix(q, testq, y, names, indices_s, seed, h):
    """Compute the next-field choice for each method on exactly the same prefix."""
    s = indices_s
    rows = [dict(method='prefix', field=None, fit_s=0., score_s=0.)]
    zeros = np.zeros(len(y),dtype=np.int64)
    zero_test = np.zeros(testq.shape[1],dtype=np.int64)
    def choose(method,g,gt,fit_s,control=False,include_mi=False,**kwargs):
        clock = perf_counter()
        options = ([None] if include_mi or not control else []) + (s if control else [])
        # Keep the controlling field for diagnostics, including CMIM's initial MI ceiling.
        vals = np.full(len(q),np.inf)
        limits = np.zeros(len(q),dtype=int)
        for ix,j in enumerate(options):
            v = score(q,y,g,[None if j is None else q[j]],s,h)
            limits[v<vals] = ix
            vals = np.minimum(vals,v)
        vals[s] = -np.inf
        top = float(vals.max())
        ties = np.flatnonzero(vals>=top-TOL)
        best = int(ties[0])
        runner = float(np.partition(vals,-2)[-2]) if len(q)-len(s)>1 else None
        elapsed = perf_counter()-clock
        limit = options[limits[best]]
        a,b = (g,gt) if limit is None else refine(g,gt,q[limit],testq[limit])
        child,ct = refine(a,b,q[best],testq[best])
        parent = profile(a,b,y)
        sub = profile(child,ct,y)
        assert abs(parent['h_y']-sub['h_y']-top) < 1e-8
        rows.append(dict(method=method,field=names[best],fit_s=fit_s,score_s=elapsed,
                         control=None if limit is None else names[limit],
                         score=top,ties=len(ties),margin=top-runner if runner is not None else None,
                         nvalues=int(np.unique(q[best]).size),parent=parent,child=sub,**kwargs))

    choose('CMIM',zeros,zero_test,0.,control=True,include_mi=True)
    clock = perf_counter()
    j,jt = route_joint(q[s],testq[s])
    choose('joint',j,jt,perf_counter()-clock)
    clock = perf_counter()
    a = np.ascontiguousarray(q[s].T,dtype=np.float64)
    divisor = np.maximum(1,a.max(0))
    a /= divisor
    test_a = np.ascontiguousarray(testq[s].T,dtype=np.float64)/divisor
    tree = BallTree(**dict(OPTIONS,purity_mode='bic')).fit(a,y)
    g = tree.predict(a)
    fit_s = perf_counter()-clock
    gt = tree.predict(test_a)
    m = tree.n_leaves
    assert sum(tree.stops.values()) == m
    assert len(pd.unique(j*m+g))==int(j.max())+1
    choose('GB',g,gt,fit_s,stops=tree.stops)
    choose('GB_min',g,gt,fit_s,control=True)
    clock = perf_counter()
    if m > 1:
        km = KMeans(n_clusters=m,n_init=3,random_state=seed)
        kg = km.fit_predict(a)
        kt = perf_counter()-clock
        kgt = km.predict(test_a)
        clock = perf_counter()
        dt = DecisionTreeClassifier(criterion='entropy',max_leaf_nodes=m,
                                    min_samples_leaf=OPTIONS['min_leaf'],random_state=seed).fit(a,y)
        dg = dt.apply(a)
        tt = perf_counter()-clock
        dgt = dt.apply(test_a)
    else:
        kg = dg = zeros
        kgt = dgt = zero_test
        kt = tt = 0.
    for method,groups,routed,secs in [('KM',kg,kgt,kt),('Tree',dg,dgt,tt)]:
        fit_ids,labels = pd.factorize(groups)
        choose(method,fit_ids.astype(np.int64),pd.Index(labels).get_indexer(routed),secs,target=m)
    return rows


def select_job(ds,key,p,k):
    dest = OUT / ds / key
    path = dest / str(p)
    output = path/f'picks_{k}.json'
    if output.exists():
        return
    info = read(path/'fit.json')
    names = info['names']
    fixed = read(dest/'1'/'fit.json')['order']
    tr,_ = indices(dest,p)
    y = np.load(ROOT/ds/'y.npy')[tr]
    q = np.load(path/'q.npy',mmap_mode='r')
    testq = np.load(path/'testq.npy',mmap_mode='r')
    h = kernel()
    memo = {}
    record = {}
    for branch, order in [('refit',info['order']), ('locked',fixed)]:
        prefix = order[:k-1]
        if len(prefix)<k-1 or not set(prefix).issubset(names) or len(names)<k:
            record[branch] = dict(prefix=prefix,reason="insufficient training field coverage")
            continue
        ix = tuple(names.index(v) for v in prefix)
        if ix not in memo:
            memo[ix] = make_prefix(q,testq,y,names,list(ix),int(key.split('_')[0]),h)
        rows = memo[ix]
        if branch=='refit':
            assert rows[1]['field'] == order[k-1]
        record[branch] = dict(prefix=prefix,rows=rows)
    save(output,record)
    print("select",ds,key,p,k,len(memo),flush=True)


def evaluation_jobs(ds, key, scales, budgets):
    """Deduplicate within the same fold, RF training size and original-order field set."""
    dest = OUT/ds/key
    original = read(ROOT/ds/'registry.json')['names']
    tasks = set()
    links = []
    for p,k in itertools.product(scales,budgets):
        data = read(dest/str(p)/f'picks_{k}.json')
        for branch, entry in data.items():
            if 'reason' in entry:
                continue
            for row in entry['rows']:
                fields = entry['prefix']+([row['field']] if row['field'] else [])
                tag = '-'.join(map(str,sorted(original.index(f) for f in fields)))
                for rf in sorted({p,100}):
                    tasks.add((ds,key,rf,tag))
                    links.append(dict(p=p,k=k,branch=branch,method=row['method'],rf=rf,tag=tag))
    save(dest/'links.json',links)
    return sorted(tasks)


def eval_job(ds,key,p,tag):
    dest = OUT/ds/key
    path = dest/str(p)
    filename = path/'eval'/(tag+'.json')
    if filename.exists():
        return
    meta = read(dest/'sample.json')
    original = read(ROOT/ds/'registry.json')['names']
    names = read(path/'fit.json')['names']
    cols = [names.index(original[int(i)]) for i in tag.split('-')]
    assert cols == sorted(set(cols))
    tr,te = indices(dest,p)
    y = np.load(ROOT/ds/'y.npy')
    if p==100:
        z = np.load(ROOT/ds/f"{key}_refit.npy",mmap_mode='r')[cols].T.copy()
        train,test = z[tr],z[te]
        del z
    else:
        z = np.load(path/'z.npy',mmap_mode='r')[cols].T.copy()
        train,test = z[:len(tr)],z[len(tr):]
    yt = y[tr]
    start = perf_counter()
    model = RandomForestClassifier(n_estimators=64,class_weight='balanced',n_jobs=1,
                                   random_state=int(key.split('_')[0])).fit(train,yt)
    fit = perf_counter()-start
    start = perf_counter()
    prob = aligned_proba(model.predict_proba(test),model.classes_,len(meta['labels']))
    pred = prob.argmax(1)
    elapsed = perf_counter()-start
    metrics,classes,cm = assess(y[te],pred,meta['labels'],meta['rare'])
    loss = log_loss(y[te],prob/prob.sum(axis=1,keepdims=True),
                    labels=np.arange(len(meta['labels'])))/np.log(2)
    assert cm.sum()==len(te)
    save(filename,dict(**metrics,fit_s=fit,predict_s=elapsed,loss_bits=float(loss),
          zero_true=float((prob[np.arange(len(te)),y[te]]==0).mean()),
          cols=cols,cm=cm.tolist(),recall=[r['recall'] for r in classes]))
    print("rf",ds,key,p,tag,flush=True)


def run(smoke=False, resume=False):
    OUT.mkdir(exist_ok=True,parents=True)
    jobs = int(os.getenv("P1_JOBS","24"))
    specs = list(itertools.product(('X','Edge'),SEEDS,(1,2,3)))
    if smoke:
        specs = [s for s in specs if s[1:]==(42,1)]
    scales = (1,3,100) if smoke else SCALES
    budgets = (5,) if smoke else BUDGETS
    keys = [(ds,f'{s}_{f}') for ds,s,f in specs]
    script_files = ['scripts/'+n for n in ('p1_curve.py','safe_rank.py','safe_registry.py',
                    'safe_counts.cpp','run_a100.sh','industrial_cv3.py','granularity_study.py','full_data.py')]
    script_files += ['gbfs/'+n+'.py' for n in ('balls','information','reporting')]
    config = dict(source=str(ROOT),scales=list(scales),budgets=list(budgets),smoke=smoke,
                  python=platform.python_version(),sklearn=sklearn.__version__,numpy=np.__version__,
                  pandas=pd.__version__,trials=TRIALS,options=OPTIONS,seeds=list(SEEDS),
                  sha256={n:sha(Path(n)) for n in script_files})
    if resume:
        assert read(OUT/'config.json')==config
    else:
        assert not (OUT/'config.json').exists()
        save(OUT/'config.json',config)
    subprocess.run(['g++','-O3','-shared','-fPIC','scripts/safe_counts.cpp','-o',str(OUT/'counts.so')],check=True)
    print("P1",OUT,"jobs",jobs,"folds",len(keys),flush=True)
    def stage(name, func, tasks):
        start = perf_counter()
        print("begin",name,len(tasks),flush=True)
        Parallel(n_jobs=min(jobs,len(tasks)),batch_size=1)(
            delayed(func)(*t) for t in tasks)
        print("end",name,round(perf_counter()-start,2),flush=True)
    stage("sample",sample_fold,specs)
    fits = [(ds,key,p) for p in reversed(scales) for ds,key in keys]
    stage("encode",prepare,fits)
    picks = sorted([t+(k,) for t in fits for k in budgets],
                   key=lambda x: -(5 if x[0]=='X' else 1)*x[2]*x[3])
    if smoke:
        # Two real 1% and 3% runs only. 100% is prepared for input identity checks.
        picks = [t for t in picks if t[2]!=100]
    stage("select",select_job,picks)
    tasks = []
    for ds,key in keys:
        tasks += evaluation_jobs(ds,key,(1,3) if smoke else scales,budgets)
    if smoke:
        tasks = [t for t in tasks if t[2]!=100]
    tasks.sort(key=lambda t: -((5 if t[0]=='X' else 1)*(t[2]+15)*(1+t[3].count('-'))))
    stage("rf",eval_job,tasks)
    save(OUT/'done.json',dict(folds=len(keys),fits=len(fits),picks=len(picks),evaluations=len(tasks)))
    print('complete',flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--resume',action='store_true')
    opts = parser.parse_args()
    run(opts.smoke,opts.resume)

