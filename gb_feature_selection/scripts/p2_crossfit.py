"""P2 group cross-fitting on P1 development samples. No outer test outcomes."""
import argparse
import itertools
import os
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import adjusted_rand_score, confusion_matrix
from sklearn.tree import DecisionTreeClassifier

from gbfs.balls import BallTree
from gbfs.information import conditional_entropy
from scripts.full_data import SOURCES
from scripts.industrial_cv3 import OPTIONS
from scripts.p1_curve import heldout_codes, kernel, read, route_joint, save, sha
from scripts.p1_support import check_chosen, ids, support
from scripts.safe_rank import encode, rank, score
from scripts.safe_registry import CATS, SEEDS


P1 = Path(os.getenv('P2_SOURCE', 'runs/full3_20270101_002949_1523601'))
OUT = Path(os.getenv('IFFS_OUT', 'runs/p2'))
LEVELS = (1, 3, 100)
BUDGETS = {'X': (5, 8), 'Edge': (5, 8, 12)}
METHODS = ('joint', 'GB', 'KM', 'Tree')
TOL = 1e-10
TRIALS = 32


def split_groups(groups, labels, levels, seed, trials=TRIALS):
    """Assign whole groups in blocks, using only size and class imbalance."""
    groups, labels, levels = map(np.asarray, (groups, labels, levels))
    rng = np.random.default_rng(seed)
    _, first, inv, sizes = np.unique(groups, return_index=True, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    entry = levels[first]
    assert np.array_equal(entry[inv], levels) and set(entry) <= set(LEVELS)
    chosen = np.zeros(len(first), dtype=bool)
    balance = np.zeros(int(labels.max())+1, dtype=np.int64)
    for p in LEVELS:
        pool = np.flatnonzero(entry == p)
        if not len(pool):
            continue
        target = int(sizes[entry <= p].sum() // 2) - int(sizes[chosen].sum())
        mask = (levels == p)
        y = labels[mask]
        ref = np.bincount(y, minlength=len(balance))
        local = inv[mask]
        best = None
        for _ in range(trials):
            take = np.zeros(len(first), dtype=bool)
            room = target
            order = rng.permutation(pool)
            while room > 0 and len(order):
                ends = np.cumsum(sizes[order])
                count = int(np.searchsorted(ends, room, side='right'))
                if count:
                    take[order[:count]] = True
                    room -= int(ends[count-1])
                if count == len(order) or not room:
                    break
                order = order[count+1:]
                order = order[sizes[order] <= room]
            diff = balance + 2*np.bincount(y[take[local]], minlength=len(balance)) - ref
            loss = (abs(room), int(np.abs(diff).sum()))
            if best is None or loss < best[0]:
                best = (loss, take, diff)
        chosen |= best[1]
        balance = best[2]
    return chosen[inv]


def prepare(source, ds, seed, fold):
    key = f'{seed}_{fold}'
    dest = OUT/ds/key
    dest.mkdir(exist_ok=True, parents=True)
    base = P1/ds/key
    rec = read(base/'sample.json')
    assert sha(base/'sampling.npz') == rec['indices_sha256']
    assert sha(source/ds/(key+'.npy')) == rec['split_sha256']
    split = np.load(source/ds/(key+'.npy'),mmap_mode='r')
    with np.load(base/'sampling.npz') as samp:
        dev = samp['dev']
        levels = samp['level']
        assert np.array_equal(dev, np.flatnonzero(split != 2))
        assert np.array_equal(samp['test'], np.flatnonzero(split == 2))
    # Nested entries at 10/30/100 join only in the last P2 block.
    levels = np.where(levels <= 3, levels, 100).astype(np.int16)
    y = np.load(source/ds/'y.npy',mmap_mode='r')[dev]
    all_g = np.load(source/ds/'groups.npy',mmap_mode='r')
    g = all_g[dev]
    assert not np.intersect1d(g,all_g[split == 2]).size
    state = seed*1000 + fold*10 + (1 if ds=='X' else 2)
    half = split_groups(g, y, levels, state)
    assert not np.intersect1d(g[half], g[~half]).size
    detail = []
    for p in LEVELS:
        keep = levels <= p
        a, b = keep & half, keep & ~half
        label_n = len(rec['labels'])
        ca, cb = (np.bincount(y[t],minlength=label_n) for t in (a,b))
        ref = next(z for z in rec['samples'] if z['p']==p)
        assert (ca+cb).tolist() == ref['counts']
        assert int(a.sum()+b.sum()) == ref['n'] and min(a.sum(),b.sum()) > 0
        detail.append(dict(p=p, a=ca.tolist(), b=cb.tolist(), n=ref['n'],
                         ga=int(np.unique(g[a]).size), gb=int(np.unique(g[b]).size),
                         tv=float(np.abs(ca/ca.sum()-cb/cb.sum()).sum()/2)))
    pack = dest/'halves.npz'
    np.savez(pack,dev=dev,level=levels,half=half)
    save(dest/'split.json',dict(ds=ds, seed=seed, fold=fold, state=state, labels=rec['labels'],
         source_split=rec['split_sha256'], source_sampling=rec['indices_sha256'], samples=detail,
         digest=sha(pack)))
    print('split',ds,key,[(sum(x['a']),sum(x['b'])) for x in detail],flush=True)


def transform(raw, names, nfit):
    """Raw columns have fit rows first and verification rows last."""
    train, valid = np.arange(nfit), np.arange(nfit, raw.shape[1])
    z, q, kept, params = encode(raw, train, names)
    for name in kept:
        if name in CATS:
            col = raw[names.index(name),:nfit]
            params[name]['mode'] = int(np.bincount(col[np.isfinite(col)].astype(int)).argmax())
    held = heldout_codes(raw, train, valid, names, kept, params, q)
    assert held.min() >= -1 and held.max() < 255
    # For discrete counting only, shift codes by one to reserve zero for unknown.
    # Geometry projects the original signed codes in the fitted scale.
    valid_q = np.ascontiguousarray(held + 1, dtype=np.uint8)
    assert np.array_equal(valid_q.astype(np.int16)-1,held)
    return z, np.ascontiguousarray(q), valid_q, held, kept


def partitions(x, y, seed, other=None):
    """GB fitted on x only. Match K-means and tree to its current leaf count."""
    gb = BallTree(**dict(OPTIONS,purity_mode='bic')).fit(x, y)
    m = gb.n_leaves
    assert sum(gb.stops.values()) == m
    own, routed = {'GB':gb.predict(x)}, {}
    if other is not None:
        routed['GB'] = gb.predict(other)
    if m == 1:
        for name in ['KM','Tree']:
            own[name] = np.zeros(len(x),dtype=np.int64)
            if other is not None:
                routed[name] = np.zeros(len(other),dtype=np.int64)
    else:
        km = KMeans(n_clusters=m, n_init=3, random_state=seed).fit(x)
        own['KM'] = km.predict(x)
        if other is not None:
            routed['KM'] = km.predict(other)
        dt = DecisionTreeClassifier(criterion='entropy',max_leaf_nodes=m,
                         min_samples_leaf=OPTIONS['min_leaf'],random_state=seed).fit(x,y)
        own['Tree'] = dt.apply(x)
        if other is not None:
            routed['Tree'] = dt.apply(other)
    assert np.unique(own['GB']).size == m
    assert np.bincount(own['GB']).min() >= OPTIONS['min_leaf']
    return own, routed, gb.stops


def top(v):
    return np.flatnonzero(np.asarray(v) >= np.max(v)-TOL)


def gain_profile(q,y,group,all_ids,eligible,h):
    group = pd.factorize(group)[0].astype(np.int64)
    v = score(q,y,group,[None],[],h)[eligible]
    assert np.isfinite(v).all()
    stats = support(group,y,all_ids)
    counts = np.bincount(group)
    hy = conditional_entropy(y,group,int(y.max())+1)
    assert v.min() >= 0 and v.max() <= hy + 1e-9
    stats.update(h_y=hy,minimum=int(counts.min()),median=float(np.median(counts)),
                 maximum=int(counts.max()),small=float(counts[counts<5].sum()/len(y)),
                 singleton=float(counts[counts==1].sum()/len(y)))
    return dict(profile=stats,gains=v.tolist()),group


def study_prefix(q, qv, signed, y, yv, names, prefix, seed, lib, all_fit, all_valid):
    eligible = [j for j in range(len(q)) if j not in prefix]
    sx = np.ascontiguousarray(q[prefix].T, dtype=float)
    scale = np.maximum(1.,sx.max(axis=0))
    sx /= scale
    vx = np.ascontiguousarray(signed[prefix].T, dtype=float) / scale
    train, frozen, stops = partitions(sx,y,seed,vx)
    rebuilt, _, val_stops = partitions(vx,yv,seed)
    train['joint'],routed = route_joint(q[prefix],signed[prefix])
    frozen['joint'] = rebuilt['joint'] = ids(qv,prefix)
    seen = routed >= 0
    # An unseen tuple must not be pooled with other unseen tuples.
    assert np.unique(routed[seen]).size == np.unique(frozen['joint'][seen]).size
    assert not np.intersect1d(frozen['joint'][seen], frozen['joint'][~seen]).size
    records = {}
    for name in METHODS:
        rec = {}
        for stage, codes, labels, mapping, every in [
            ('fit',q,y,train,all_fit), ('frozen',qv,yv,frozen,all_valid),
            ('rebuilt',qv,yv,rebuilt,all_valid)]:
            if name=='joint' and stage=='rebuilt':
                rec[stage] = rec['frozen']
                mapping[name] = frozen[name]
                continue
            info,g = gain_profile(codes,labels,mapping[name],every,eligible,lib)
            mapping[name] = g
            rec[stage] = info
            if name != 'joint':
                # Geometry may combine tuples but must never split an identical tuple.
                j = mapping['joint']
                assert pd.unique(j * (int(g.max())+1) + g).size == int(j.max())+1
                assert info['profile']['h_y'] >= records['joint'][stage]['profile']['h_y'] - 1e-9
        rec['ari'] = float(adjusted_rand_score(frozen[name],rebuilt[name]))
        records[name] = rec
    candidates = [names[i] for i in eligible]
    # Only the fit-side winner can be passed to downstream classification.
    for name in METHODS:
        rec = records[name]
        win = int(top(rec['fit']['gains'])[0])
        j = eligible[win]
        rec['selected'] = names[j]
        for stage,codes,labels,groups in [
            ('fit',q,y,train),('frozen',qv,yv,frozen),('rebuilt',qv,yv,rebuilt)]:
            info = rec[stage]
            selected_gain, selected_h = check_chosen(groups[name],labels,codes[j],info['profile']['h_y'])
            assert abs(selected_gain-info['gains'][win]) < 1e-8
            joint = records['joint'][stage]
            joint_gain, joint_h = check_chosen(groups['joint'],labels,codes[j],joint['profile']['h_y'])
            assert abs(joint_gain-joint['gains'][win]) < 1e-8
            assert selected_h+1e-8 >= joint_h
            info.update(choice_h=selected_h,choice_joint_h=joint_h)
    return dict(prefix=[names[i] for i in prefix],candidates=candidates,
                unknown_prefix=float((signed[prefix]<0).any(0).mean()),
                unknown_candidates=float((signed[eligible]<0).any(0).mean()),
                unseen_tuple=float((~seen).mean()),stops=stops,rebuilt_stops=val_stops,
                methods=records)


def check_rf(z, q, signed, names, prefix, picks, y, yv, classes, seed):
    """An explanatory 8th-field probe on the inner verification half only."""
    links, results = {}, {}
    for method, field in {'prefix':None,**picks}.items():
        index = names.index(field) if field else None
        cols = sorted(prefix + ([] if index is None else [index]))
        base = np.ascontiguousarray(z[cols].T,dtype=np.float32)
        for mode in ('raw','binned'):
            x = base
            reuse = mode=='raw' or index is None
            if not reuse:
                x = base.copy()
                x[:,cols.index(index)] = np.r_[q[index],signed[index]]
                reuse = np.array_equal(x, base)
            tag = ('base' if index is None else str(index))+('_raw' if reuse else '_binned')
            links[method+'_'+mode] = tag
            if tag in results:
                continue
            clf = RandomForestClassifier(n_estimators=64,n_jobs=1,class_weight='balanced',
                                         random_state=seed).fit(x[:len(y)],y)
            pred = clf.predict(x[len(y):])
            cm = confusion_matrix(yv,pred,labels=np.arange(classes))
            assert np.array_equal(cm.sum(axis=1),np.bincount(yv,minlength=classes))
            results[tag] = dict(columns=[names[j] for j in cols],cm=cm.tolist())
    return dict(links=links,models=results)


def direction(source,ds,seed,fold,p,side):
    start = perf_counter()
    dest = OUT/ds/f'{seed}_{fold}'
    path = dest/str(p)/(side+'.json')
    src = source/ds
    meta = read(src/'registry.json')
    with np.load(dest/'halves.npz') as halves:
        ids_dev, level, half = (halves[k] for k in ('dev','level','half'))
        choose = half if side=='A' else ~half
        tr,va = ids_dev[(level<=p)&choose], ids_dev[(level<=p)&~choose]
    assert len(tr) and len(va)
    row_ids = np.r_[tr,va]
    labels = np.load(src/'y.npy',mmap_mode='r')
    y,yv = labels[tr],labels[va]
    nclasses = len(meta['labels'])
    raw = np.load(src/'data.npy',mmap_mode='r')[:,row_ids].copy(order='C')
    z,q,qv,signed,names = transform(raw,meta['names'],len(tr))
    del raw
    h = kernel()
    max_k = max(BUDGETS[ds])
    order,_ = rank(None,q,y,'CMIM',max_k,h)
    assert len(order)==max_k and len(names)>max_k
    full_a, full_b = ids(q,range(len(q))), ids(qv,range(len(qv)))
    result = dict(ds=ds,seed=seed,fold=fold,p=p,side=side,names=names,
                  missing_fit=np.flatnonzero(np.bincount(y,minlength=nclasses)==0).tolist(),
                  missing_valid=np.flatnonzero(np.bincount(yv,minlength=nclasses)==0).tolist(),
                  unknown_by_column={name:float((signed[i]<0).mean()) for i,name in enumerate(names)
                                     if name in CATS},
                  order=[names[i] for i in order],cases={})
    for k in BUDGETS[ds]:
        rec = study_prefix(q,qv,signed,y,yv,names,order[:k-1],seed,h,full_a,full_b)
        result['cases'][str(k)] = rec
    t = perf_counter()
    picks = {name:r['selected'] for name,r in result['cases']['8']['methods'].items()}
    result['rf'] = check_rf(z,q,signed,names,order[:7],picks,y,yv,nclasses,seed)
    result['time'] = dict(selection=t-start,rf=perf_counter()-t)
    path.parent.mkdir(exist_ok=True,parents=True)
    save(path,result)
    print('direction',ds,seed,fold,p,side,'n',len(tr),len(va),
          'seconds',round(perf_counter()-start,2),'rf',len(result['rf']['models']),flush=True)


def run(smoke=False):
    jobs = int(os.environ.get('P2_JOBS','24'))
    previous = read(P1/'config.json')
    assert not previous['smoke'] and read(P1/'done.json')['picks']==450
    source = Path(previous['source'])
    OUT.mkdir(parents=True,exist_ok=True)
    assert not (OUT/'config.json').exists()
    scripts = list(previous['sha256'])+['scripts/p1_support.py','scripts/p2_crossfit.py']
    manifest = {n:sha(Path(n)) for n in scripts}
    for name,digest in previous['sha256'].items():
        if name != 'scripts/run_a100.sh':
            assert manifest[name]==digest, name
    assert tuple(previous['seeds'])==tuple(SEEDS)
    data = {}
    for ds,(filename,n,classes,digest) in SOURCES.items():
        reg = read(source/ds/'registry.json')
        assert sha(Path('../datasets')/filename)==reg['sha256']==digest
        assert reg['n']==n and len(reg['labels'])==classes
        data[ds]=dict(n=n,source_sha256=digest,labels=reg['labels'],
                      cache={v:sha(source/ds/(v+'.npy')) for v in ('y','groups','data')})
    config = dict(p1=str(P1),source=str(source),p1_config=sha(P1/'config.json'),data=data,
                  seeds=list(SEEDS),scales=list(LEVELS),budgets=BUDGETS,jobs=jobs,
                  methods=list(METHODS),smoke=smoke,options=dict(OPTIONS,purity_mode='bic'),
                  trials=TRIALS,tol=TOL,sha256=manifest,python=platform.python_version(),
                  numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__)
    save(OUT/'config.json',config)
    subprocess.run(['g++','-O3','-shared','-fPIC','scripts/safe_counts.cpp','-o',str(OUT/'counts.so')],check=True)
    specs = list(itertools.product(('Edge','X'),SEEDS,(1,2,3)))
    if smoke:
        specs = [v for v in specs if v[1:]==(42,1)]
    print('P2',OUT,'jobs',jobs,'smoke',smoke,flush=True)
    def stage(title,fn,tasks):
        start = perf_counter()
        print('begin',title,len(tasks),flush=True)
        Parallel(n_jobs=min(jobs,len(tasks)),batch_size=1)(
            delayed(fn)(source,*item) for item in tasks)
        print('end',title,round(perf_counter()-start,2),flush=True)
    stage('split',prepare,specs)
    params = (1,3) if smoke else (100,3,1)
    jobspec = sorted([v+(p,side) for v in specs for p in params for side in ('A','B')],
                     key=lambda v: -(v[3]*(5 if v[0]=='X' else 1)))
    stage('crossfit',direction,jobspec)
    cases = models = 0
    for ds,seed,fold,p,side in jobspec:
        result = read(OUT/ds/f'{seed}_{fold}'/str(p)/(side+'.json'))
        assert (result['ds'],result['seed'],result['fold'],result['p'],result['side']) == (ds,seed,fold,p,side)
        assert sorted(map(int,result['cases']))==list(BUDGETS[ds])
        cases += len(result['cases'])
        models += len(result['rf']['models'])
    done = dict(splits=len(specs),directions=len(jobspec),prefixes=cases,
                comparisons=cases*len(METHODS),rf_models=models)
    save(OUT/'done.json',done)
    print('complete',done,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    run(parser.parse_args().smoke)
