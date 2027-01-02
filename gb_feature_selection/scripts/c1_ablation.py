"""C1: fixed-prefix, fixed-partition candidate and redundancy ablations on a100."""
import argparse
import ctypes
import gzip
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import subprocess
from time import perf_counter

from joblib import Parallel, delayed
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier

from gbfs.reporting import assess
from scripts.industrial_cv3 import OPTIONS
from scripts.p1_curve import read, save, sha, aligned_proba, SCALES, TOL
from scripts.p1_support import ids
from scripts.p2_audit import audit_encoding
from scripts.p2_crossfit import partitions, transform
from scripts.safe_rank import score, rank
from scripts.safe_registry import SEEDS
from scripts.full_data import SOURCES

P1 = Path('runs/full3_20270101_002949_1523601')
P2 = Path('runs/full3_20270101_015029_1580841')
OUT = Path(os.environ.get('IFFS_OUT', 'runs/c1'))
BUDGETS = (5, 8)
BASE = ('prefix','CMIM','joint','GB','GB_min','KM','Tree')
FAMILIES = ('GB','KM','Tree')
METHODS = BASE + ('GB_copy','GB_res','GB_guard','GB_in','GB_strict','GB_loose',
                  'GB_zero','GB_weak','GB_review','KM_guard','KM_review','Tree_guard','Tree_review')
PARAMS = dict(support_count=8, support_fraction=.90, min_n=64, baseline_min=.05,
              main=[.03,.10,.10], strict=[.01,.05,.05], loose=[.05,.20,.20],
              penalty=.1, weak=.3)
P2_LAUNCH = 'd96713ebbb9057d6fccb29932b983ea2f6485bc2d37e516006ba1e7fa715fb3b'


def lib_for(root):
    h = ctypes.CDLL(str((root/'counts.so').resolve()))
    h.gains.restype = None
    return h


def winner(values):
    v = np.asarray(values, dtype=float)
    assert np.isfinite(v).all() and len(v)
    best = float(v.max())
    ties = np.flatnonzero(v >= best-TOL)
    return int(ties[0]), int(len(ties)), best


def modal_check(fit_s, fit_a, val_s, val_a):
    """No validation values are used to create the codebook or select a mode."""
    m, b = int(fit_s.max())+1, int(fit_a.max())+1
    hist = np.bincount(fit_s.astype(np.int64)*b + fit_a, minlength=m*b).reshape(m,b)
    counts = hist.sum(1)
    fallback = int(hist.sum(0).argmax())
    mapping = np.where(counts>0,hist.argmax(1),fallback)
    # Both unfamiliar negative codes and out-of-domain numeric codes fall back.
    idx = np.where((val_s >= 0) & (val_s < m), val_s, m)
    pred = np.r_[mapping,fallback][idx]
    return (int(np.count_nonzero(pred != val_a)), int(np.count_nonzero(val_a != fallback)),
            int(np.count_nonzero(np.r_[counts,0][idx] >= PARAMS['support_count'])))


def profile(q, signed, y, yv, s, eligible, available, seed, lib):
    """Fit each partition once. All its alternative scores share its member IDs."""
    x = np.ascontiguousarray(q[s].T, dtype=np.float64)
    scale = np.maximum(1.,x.max(axis=0))
    x /= scale
    same = signed is None
    z = None if same else np.ascontiguousarray(signed[s].T,dtype=np.float64)/scale
    own, routed, stops = partitions(x, y, seed, z)
    if same:
        signed, qv, routed = q, q, own
    else:
        assert signed.max()<255 and signed.min()>=-1
        qv = np.ascontiguousarray(signed+1,dtype=np.uint8)
    assert np.isfinite(x).all()
    n = len(yv)
    cache, result = {}, {}
    for family in FAMILIES:
        g, gv = own[family], routed[family]
        B = score(q,y,g,[None],s,lib)[eligible]
        controls = np.stack([score(q,y,g,[q[j]],s,lib)[eligible] for j in s])
        control_pos = np.argmax(controls <= controls.min(0)+TOL,axis=0)
        control = np.asarray(s)[control_pos]
        if same:
            check_base = B
            check_after = controls[control_pos,np.arange(len(eligible))]
        else:
            check_base = score(qv,yv,gv,[None],s,lib)[eligible]
            check_after = np.empty(len(eligible))
            for j in np.unique(control):
                # Evaluate the fit-chosen control, never re-minimize on validation.
                use = np.flatnonzero(control==j)
                code = np.ascontiguousarray(qv[np.asarray(eligible)[use]])
                check_after[use] = score(code,yv,gv,[qv[j]],[],lib)
        counters=[]
        for i,j in zip(eligible,control):
            key=(i,int(j))
            if key not in cache:
                cache[key] = modal_check(q[j],q[i],signed[j],signed[i])
            counters.append(cache[key])
        error, base_error, support = np.asarray(counters).T
        result[family] = dict(n=n, n_fit=len(y), groups=int(np.unique(g).size),
             fingerprint=hashlib.sha256(np.ascontiguousarray(g,dtype=np.int64).tobytes()).hexdigest(),
             fit=B, minimum=controls.min(0), control=control, checked=check_base, after=check_after,
             err=error, base_err=base_error, support=support,
             valid=np.asarray(available)[eligible] & np.asarray(available)[control])
    return result, stops


def combine(parts):
    """Aggregate out-of-fold errors and restored scores by held-out sample count."""
    n = sum(d['n'] for d in parts)
    e = sum(d['err'] for d in parts)/n
    e0 = sum(d['base_err'] for d in parts)/n
    coverage = np.minimum.reduce([d['support']/d['n'] for d in parts])
    avail = np.logical_and.reduce([d['valid'] for d in parts])
    ok = avail & (coverage >= PARAMS['support_fraction']) & (min(d['n'] for d in parts)>=PARAMS['min_n'])
    b = sum(d['n']*d['checked'] for d in parts)/n
    a = sum(d['n']*d['after'] for d in parts)/n
    # Missing evidence cannot be treated as a zero residual.
    ratio = np.divide(a,b,out=np.ones_like(b,dtype=float),where=b>TOL)
    relative = np.divide(e,e0,out=np.ones_like(e),where=e0>TOL)
    out = dict(e=e,e0=e0,coverage=coverage,available=avail,supported=ok,
               base=b,restored=a,r=ratio,e_ratio=relative)
    for name in ('main','strict','loose'):
        cap,rel,res = PARAMS[name]
        copy = ok & (e0>=PARAMS['baseline_min']) & (e<=cap) & (relative<=rel)
        tiny = ok & (b>TOL) & (ratio<=res)
        if name=='main':
            out['copy'],out['res'] = copy,tiny
        out[name] = copy & tiny
    return out


def rescore(family, B, held, joint, inside=None):
    """Return score vectors. Decision rules never consume dataset or field names."""
    top = winner(B)[0]
    out = {family:B}
    def down(flag,weight=PARAMS['penalty']):
        return np.where(flag,weight*B,B)
    out[family+'_guard'] = down(held['main'])
    if held['main'][top]:
        out[family+'_review'] = joint if joint.max()>TOL else out[family+'_guard']
    else:
        out[family+'_review'] = B
    if family=='GB':
        for label in ('copy','res','strict','loose'):
            out['GB_'+label] = down(held[label])
        out['GB_zero'] = down(held['main'],0.)
        out['GB_weak'] = down(held['main'],PARAMS['weak'])
        out['GB_in'] = down(inside['main'])
    return out


def plain(record):
    return {k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in record.items()}


def inner_codes(raw,names,train,verify):
    """Retain the fixed names. A constant/missing training column has no evidence."""
    z,q,_,signed,used = transform(raw[:,np.r_[train,verify]],names,len(train))
    del z
    pos = [names.index(v) for v in used]
    full = np.zeros((len(names),len(train)),dtype=np.uint8)
    val = np.zeros((len(names),len(verify)),dtype=np.int16)
    full[pos],val[pos] = q,signed
    avail = np.zeros(len(names),bool)
    avail[pos] = True
    return full,val,avail


def resolve(source,ds,key,p):
    d = P1/ds/key
    d2 = P2/ds/key
    samp = read(d/'sample.json')
    reg = read(d2/'split.json')
    assert reg['source_sampling']==samp['indices_sha256']==sha(d/'sampling.npz')
    assert reg['source_split']==samp['split_sha256']==sha(source/ds/(key+'.npy'))
    assert reg['digest']==sha(d2/'halves.npz')
    split = np.load(source/ds/(key+'.npy'))
    with np.load(d/'sampling.npz') as raw, np.load(d2/'halves.npz') as saved:
        dev = raw['dev']
        assert np.array_equal(dev,saved['dev']) and np.array_equal(dev,np.flatnonzero(split!=2))
        assert np.array_equal(raw['test'],np.flatnonzero(split==2))
        assert np.array_equal(saved['level'],np.where(raw['level']<=3,raw['level'],100))
        subset = raw['level'] <= p
        tr,te,half = dev[subset], raw['test'], saved['half'][subset]
    groups = np.load(source/ds/'groups.npy',mmap_mode='r')
    assert not np.intersect1d(groups[tr],groups[te]).size
    assert not np.intersect1d(groups[tr[half]],groups[tr[~half]]).size
    assert len(tr)==next(r['n'] for r in samp['samples'] if r['p']==p)
    return tr,te,half,samp,reg


def compare_p1(old,entry):
    assert entry['prefix']==old['prefix']
    original={row['method']:row for row in old['rows']}
    assert set(original)==set(BASE)
    for m,row in original.items():
        new = entry['methods'][m]
        assert new['field']==row['field'],(m,new['field'],row['field'])
        if m=='prefix':
            continue
        assert abs(new['score']-row['score'])<1e-8 and new['ties']==row['ties'],(m,new,row)
        if m in FAMILIES:
            assert entry['full'][m]['groups']==row['parent']['groups']
    assert entry['stops']==original['GB']['stops']


def select_job(source,ds,key,p):
    started = perf_counter()
    seed,fold = map(int,key.split('_'))
    folder = P1/ds/key/str(p)
    tr,_,half,samp,reg = resolve(source,ds,key,p)
    meta = read(source/ds/'registry.json')
    fit = read(folder/'fit.json')
    names = fit['names']
    source_x = np.load(source/ds/'data.npy',mmap_mode='r')
    y = np.load(source/ds/'y.npy',mmap_mode='r')[tr]
    raw = np.ascontiguousarray(source_x[np.ix_([meta['names'].index(f) for f in names],tr)])
    q = np.load(folder/'q.npy',mmap_mode='r')
    assert q.shape==(len(names),len(y)) and q.flags.c_contiguous
    # Recover the P1 encoding directly, without using any test rows.
    used, check, _ = audit_encoding(raw,names,np.arange(len(y)),np.array([],dtype=int))
    assert used==names and np.array_equal(check,q)
    del check
    lib = lib_for(OUT)
    order,_ = rank(None,q,y,'CMIM',max(BUDGETS),lib)
    assert [names[j] for j in order]==fit['order'][:max(BUDGETS)]
    result = dict(ds=ds,seed=seed,fold=fold,p=p,n=len(tr),n_a=int(half.sum()),names=names,
                  source_split=samp['split_sha256'], sampling=samp['indices_sha256'],
                  halves=reg['digest'], q_sha256=sha(folder/'q.npy'),cases={})
    cases = {}
    for k in BUDGETS:
        s = order[:k-1]
        eligible = [j for j in range(len(q)) if j not in s]
        full,stops = profile(q,None,y,y,s,eligible,np.ones(len(q),bool),seed,lib)
        joint = score(q,y,ids(q,s),[None],s,lib)[eligible]
        cmim = score(q,y,np.zeros(len(y),dtype=np.int64),[None]+[q[j] for j in s],s,lib)[eligible]
        assert eligible[winner(cmim)[0]]==order[k-1]
        cases[k] = (s,eligible,full,stops,joint,cmim,{})
    for label,mask in [('A',half),('B',~half)]:
        qa,sv,available = inner_codes(raw,names,np.flatnonzero(mask),np.flatnonzero(~mask))
        for k,(s,eligible,full,stops,joint,cmim,sides) in cases.items():
            side,_ = profile(qa,sv,y[mask],y[~mask],s,eligible,available,seed,lib)
            sides[label] = side
        del qa, sv
    for k,(s,eligible,full,stops,joint,cmim,sides) in cases.items():
        candidates = [names[i] for i in eligible]
        values = dict(joint=joint,CMIM=cmim,GB_min=full['GB']['minimum'])
        diagnostics = {}
        for family in FAMILIES:
            cross = combine([sides[t][family] for t in ('A','B')])
            same = combine([full[family]])
            values.update(rescore(family,full[family]['fit'],cross,joint,same))
            diagnostics[family] = {**plain(cross),'in_sample':same['main'].tolist()}
        methods = {'prefix':dict(field=None)}
        for method,v in values.items():
            win,ties,top = winner(v)
            methods[method] = dict(field=candidates[win],score=top,ties=ties)
        assert set(methods)==set(METHODS)
        entry=dict(prefix=[names[j] for j in s], candidates=candidates, stops=stops, methods=methods,
                   joint=joint.tolist(),cmim=cmim.tolist(), diagnostic=diagnostics,
                   full={m:plain(z) for m,z in full.items()},
                   inner={side:{m:plain(z) for m,z in batch.items()} for side,batch in sides.items()})
        compare_p1(read(folder/f'picks_{k}.json')['refit'],entry)
        result['cases'][str(k)] = entry
    result['seconds']=perf_counter()-started
    save(OUT/ds/key/str(p)/'choices.json',result)
    print('selected',ds,key,p,round(result['seconds'],2),flush=True)


def held_diagnostic(source,ds,key,p):
    """Post-selection only. Fit a one-column copy probe independent of gain-based control."""
    path=OUT/ds/key/str(p)
    record=read(path/'choices.json')
    base=P1/ds/key/str(p)
    q=np.load(base/'q.npy',mmap_mode='r')
    test=np.load(base/'testq.npy',mmap_mode='r')
    _,te,_,_,_=resolve(source,ds,key,p)
    assert q.shape[1]==record['n'] and test.shape==(len(q),len(te))
    yv=np.load(source/ds/'y.npy',mmap_mode='r')[te]
    qv=np.ascontiguousarray(test+1,dtype=np.uint8)
    assert test.min()>=-1 and test.max()<255
    out={}
    lib=lib_for(OUT)
    for k,case in record['cases'].items():
        names=record['names']
        s=[names.index(f) for f in case['prefix']]
        j=ids(qv,s)
        all_gain=score(qv,yv,j,[None],s,lib)
        probes={}
        selected={x['field'] for x in case['methods'].values() if x['field'] is not None}
        for field in sorted(selected):
            idx=names.index(field)
            # The strongest training predictor is chosen without the held-out outcomes.
            fit_errors=[]
            for c in s:
                b=int(q[idx].max())+1
                hist=np.bincount(q[c].astype(np.int64)*b+q[idx],
                                 minlength=(int(q[c].max())+1)*b).reshape(-1,b)
                fit_errors.append(int(q.shape[1]-hist.max(1).sum()))
            ctrl=s[int(np.argmin(fit_errors))]
            err,mode,sup=modal_check(q[ctrl],q[idx],test[ctrl],test[idx])
            probes[field]=dict(ctrl=names[ctrl],err=err,mode=mode,support=sup,
                               gain=float(all_gain[idx]),n=len(te))
        out[k]=probes
    save(path/'held.json',out)
    print('probed',ds,key,p,flush=True)


def field_tag(original, case, method):
    extra=case['methods'][method]['field']
    names=case['prefix']+([extra] if extra is not None else [])
    return '-'.join(map(str,sorted(original.index(f) for f in names)))


def eval_job(source,ds,key,p,tag):
    """Refit every distinct input and cross-check all available P1 confusion matrices."""
    base=P1/ds/key
    meta=read(base/'sample.json')
    names=read(base/str(p)/'fit.json')['names']
    original=read(source/ds/'registry.json')['names']
    cols=[names.index(original[int(i)]) for i in tag.split('-')]
    assert cols==sorted(set(cols))
    with np.load(base/'sampling.npz') as a:
        tr,te=a['dev'][a['level']<=p],a['test']
    y=np.load(source/ds/'y.npy')
    if p==100:
        z=np.load(source/ds/f'{key}_refit.npy',mmap_mode='r')[cols].T.copy()
        train,test=z[tr],z[te]
    else:
        z=np.load(base/str(p)/'z.npy',mmap_mode='r')[cols].T.copy()
        train,test=z[:len(tr)],z[len(tr):]
    assert len(train)==len(tr) and len(test)==len(te)
    clf=RandomForestClassifier(n_estimators=64,n_jobs=1,class_weight='balanced',
                               random_state=int(key.split('_')[0]))
    start=perf_counter()
    clf.fit(train,y[tr])
    prob=aligned_proba(clf.predict_proba(test),clf.classes_,len(meta['labels']))
    elapsed=perf_counter()-start
    metrics,_,cm=assess(y[te],prob.argmax(1),meta['labels'],meta['rare'])
    prior=base/str(p)/'eval'/(tag+'.json')
    if prior.exists():
        old=read(prior)
        assert old['cols']==cols and np.array_equal(cm,old['cm']), (ds,key,p,tag)
        assert abs(old['macro_f1']-metrics['macro_f1'])<1e-10
    fn=OUT/ds/key/str(p)/'eval'/(tag+'.json')
    save(fn,dict(cm=cm.tolist(),cols=cols,prior=prior.exists(),seconds=elapsed,
                 macro_f1=metrics['macro_f1']))
    print('evaluated',ds,key,p,tag,int(prior.exists()),round(elapsed,2),flush=True)


def config(jobs,smoke):
    p2=read(P2/'config.json')
    p1=read(P1/'config.json')
    source=Path(p2['source'])
    assert p2['p1_config']==sha(P1/'config.json') and p2['p1']==str(P1)
    assert not p2['smoke'] and p1['source']==str(source)
    assert p2['options']==dict(OPTIONS,purity_mode='bic')
    assert p2['seeds']==list(SEEDS) and p1['scales']==list(SCALES)
    assert read(P2/'done.json')['directions']==180 and read(P1/'done.json')['fits']==150
    assert p2['sha256']['scripts/run_a100.sh']==P2_LAUNCH
    extra=['scripts/p2_audit.py','scripts/c1_ablation.py','docs/c1_candidate_ablation.md']
    manifest={f:sha(Path(f)) for f in list(p2['sha256'])+extra}
    for f,digest in p2['sha256'].items():
        if f!='scripts/run_a100.sh':
            assert manifest[f]==digest,f
    assert manifest['scripts/p2_audit.py']==read(P2/'audit.json')['audit_sha256']
    for ds,(file,n,classes,digest) in SOURCES.items():
        data=p2['data'][ds]
        assert sha(Path('../datasets')/file)==data['source_sha256']==digest
        assert data['n']==n and len(data['labels'])==classes
        for name,h in data['cache'].items():
            assert sha(source/ds/(name+'.npy'))==h
    return dict(source=str(source),p1=str(P1),p2=str(P2),sha256=manifest,
                p1_config=sha(P1/'config.json'),p2_config=sha(P2/'config.json'),jobs=jobs,
                smoke=smoke,data=p2['data'],options=p2['options'],params=PARAMS,methods=list(METHODS),
                scales=[1,3] if smoke else list(SCALES),budgets=list(BUDGETS),seeds=[42] if smoke else list(SEEDS),
                folds=[1] if smoke else [1,2,3],python=platform.python_version(),
                numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__)


def get_tasks(cfg):
    return [(d,f'{s}_{f}',p) for d in ('Edge','X') for s,f,p in
            itertools.product(cfg['seeds'],cfg['folds'],cfg['scales'])]


def run(smoke=False):
    jobs=int(os.environ.get('C1_JOBS','24'))
    assert not (OUT/'config.json').exists()
    print('C1',OUT,'jobs',jobs,'smoke',smoke,flush=True)
    cfg=config(jobs,smoke)
    save(OUT/'config.json',cfg)
    source=Path(cfg['source'])
    subprocess.run(['g++','-O3','-shared','-fPIC','scripts/safe_counts.cpp','-o',str(OUT/'counts.so')],check=True)
    def stage(label,job,tasks,limit):
        tic=perf_counter()
        print('begin',label,len(tasks),flush=True)
        Parallel(n_jobs=min(len(tasks),jobs,limit),batch_size=1)(delayed(job)(source,*t) for t in tasks)
        print('end',label,round(perf_counter()-tic,2),flush=True)
    tasks=get_tasks(cfg)
    tasks.sort(key=lambda t:-(5 if t[0]=='X' else 1)*t[2])
    stage('selection',select_job,tasks, min(jobs,24))
    frozen={}
    models=[]
    for ds,key,p in tasks:
        d=OUT/ds/key/str(p)
        original=read(source/ds/'registry.json')['names']
        frozen[str(d.relative_to(OUT))]=sha(d/'choices.json')
        rec=read(d/'choices.json')
        unique={field_tag(original,c,m) for c in rec['cases'].values() for m in METHODS}
        models.extend((ds,key,p,tag) for tag in sorted(unique))
    save(OUT/'frozen.json',frozen)
    stage('outer_probes',held_diagnostic,tasks,min(jobs,24))
    models.sort(key=lambda t:-(5 if t[0]=='X' else 1)*(t[2]+15)*(1+t[3].count('-')))
    stage('outer_rf',eval_job,models,jobs)
    assert all(sha(OUT/k/'choices.json')==v for k,v in frozen.items())
    nmatch=0
    for ds,key,p,tag in models:
        nmatch+=int(read(OUT/ds/key/str(p)/'eval'/(tag+'.json'))['prior'])
    result=dict(fits=len(tasks),prefixes=len(tasks)*len(BUDGETS),records=len(tasks)*len(BUDGETS)*len(METHODS),
                models=len(models),matched_p1=nmatch)
    save(OUT/'done.json',result)
    print('complete',result,flush=True)


def export(root):
    cfg=read(root/'config.json')
    assert all(sha(Path(f))==h for f,h in cfg['sha256'].items())
    data={f:read(root/f) for f in ['config.json','done.json','frozen.json']}
    folders={}
    n=0
    for ds,key,p in get_tasks(cfg):
        base=f'{ds}/{key}/{p}'
        dest=root/base
        assert sha(dest/'choices.json')==data['frozen.json'][base]
        rec=read(dest/'choices.json')
        original=read(Path(cfg['source'])/ds/'registry.json')['names']
        sample=read(P1/ds/key/'sample.json')
        links={k:{m:field_tag(original,c,m) for m in METHODS} for k,c in rec['cases'].items()}
        models={t:read(dest/'eval'/(t+'.json')) for t in sorted({v for d in links.values() for v in d.values()})}
        n+=len(models)
        folders[base]=dict(choices=rec,held=read(dest/'held.json'),links=links,models=models,
                           rare=sample['rare'],counts=sample['test_counts'],original=original)
    assert n==data['done.json']['models']
    data['folders']=folders
    payload=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()
    path=root/'derived.json.gz'
    path.write_bytes(gzip.compress(payload,compresslevel=5,mtime=0))
    print('exported',len(folders),n,path,sha(path),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--export',type=Path)
    args=parser.parse_args()
    if args.export:
        export(args.export)
    else:
        run(args.smoke)

