"""G1 generation-only ablation, with frozen C1 controls and new paired evaluations."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
from joblib import Parallel, delayed
from sklearn.cluster import KMeans
from sklearn.tree import DecisionTreeClassifier

from gbfs.balls import BallTree
from scripts import c1_ablation as c
from scripts.g1_balls import ProposalTree, trace_refinement, SSE_TOL
from scripts.p1_curve import read, save, sha, TOL
from scripts.p2_audit import audit_encoding
from scripts.safe_rank import score

C1 = Path('runs/full3_20270101_165113_1990691')
C1_LOCK = '894a4a899ffda84b1231247816630ef4440b76eca54f0f97c8c599d2b55eaf74'
OUT = c.OUT
OPTIONS = dict(c.OPTIONS, purity_mode='bic')
NEW = ('G1','KM1','Tree1')
OLD = ('GB','KM','Tree')
METHODS = ('prefix','CMIM','joint') + tuple(
    family+extra for family in (*OLD,*NEW) for extra in ('','_guard','_review'))


def fingerprint(g):
    return hashlib.sha256(np.ascontiguousarray(g,dtype=np.int64).tobytes()).hexdigest()


def make_trees(q,s,y,signed=None):
    x=np.ascontiguousarray(q[s].T,dtype=float)
    scale=np.maximum(1.,x.max(axis=0))
    x/=scale
    z=None if signed is None else np.ascontiguousarray(signed[s].T,dtype=float)/scale
    old=BallTree(**OPTIONS).fit(x,y)
    new=ProposalTree(**OPTIONS).fit(x,y)
    g,h=old.predict(x),new.predict(x)
    states,events,parent=trace_refinement(old,new,g,h)
    if z is not None:
        gv,hv=old.predict(z),new.predict(z)
        assert np.array_equal(parent[hv],gv)
    else:
        gv,hv=None,None
    detail=dict(states=states,events=events,old_stops=old.stops,new_stops=new.stops,
                old=old.n_leaves,new=new.n_leaves,parent=parent.tolist(),
                before=fingerprint(g),after=fingerprint(h))
    return x,z,g,h,gv,hv,detail


def controls(x,z,y,seed,m):
    assert m>1
    km=KMeans(n_clusters=m,n_init=3,random_state=seed).fit(x)
    tree=DecisionTreeClassifier(criterion='entropy',max_leaf_nodes=m,
             min_samples_leaf=OPTIONS['min_leaf'],random_state=seed).fit(x,y)
    for family,func in [('KM1',km.predict),('Tree1',tree.apply)]:
        yield family,func(x),None if z is None else func(z)


def compute(q,sv,y,yv,s,u,available,lib,g,gv,cache):
    """Full-fit B is independent of the control, guard and joint."""
    B=score(q,y,g,[None],s,lib)[u]
    result=dict(fit=B,n_fit=len(y),groups=int(np.unique(g).size),fingerprint=fingerprint(g))
    if sv is None:
        return result
    qv=np.ascontiguousarray(sv+1,dtype=np.uint8)
    with_col=np.stack([score(q,y,g,[q[j]],s,lib)[u] for j in s])
    ctrl=np.asarray(s)[np.argmax(with_col<=with_col.min(0)+TOL,axis=0)]
    checked=score(qv,yv,gv,[None],s,lib)[u]
    after=np.empty(len(u))
    for j in np.unique(ctrl):
        i=np.flatnonzero(ctrl==j)
        code=np.ascontiguousarray(qv[np.asarray(u)[i]])
        after[i]=score(code,yv,gv,[qv[j]],[],lib)
    check=[]
    for i,j in zip(u,ctrl):
        key=(i,int(j))
        if key not in cache:
            cache[key]=c.modal_check(q[j],q[i],sv[j],sv[i])
        check.append(cache[key])
    err,e0,support=np.asarray(check).T
    result.update(n=len(yv),minimum=with_col.min(0),control=ctrl,checked=checked,after=after,
                  err=err,base_err=e0,support=support,valid=available[u] & available[ctrl])
    return result


def profile(q,sv,y,yv,s,u,available,seed,lib,reference):
    x,z,g,h,gv,hv,detail=make_trees(q,s,y,sv)
    assert detail['before']==reference['GB']['fingerprint']
    assert detail['old']==reference['GB']['groups']
    np.testing.assert_allclose(score(q,y,g,[None],s,lib)[u],reference['GB']['fit'],atol=1e-9,rtol=0)
    if sv is not None:
        qv=np.ascontiguousarray(sv+1,dtype=np.uint8)
        np.testing.assert_allclose(score(qv,yv,gv,[None],s,lib)[u],
                                   reference['GB']['checked'],atol=1e-9,rtol=0)
    cache={}
    result={'G1':compute(q,sv,y,yv,s,u,available,lib,h,hv,cache)}
    if detail['new']==detail['old']:
        assert detail['before']==detail['after']
        for v,m in zip(NEW[1:],OLD[1:]):
            result[v]={k:np.asarray(a) if isinstance(a,list) else a for k,a in reference[m].items()}
    else:
        for v,t,tv in controls(x,z,y,seed,detail['new']):
            result[v]=compute(q,sv,y,yv,s,u,available,lib,t,tv,cache)
    for fam in NEW:
        assert 1<=result[fam]['groups']<=detail['new']
    return result,detail


def select_job(source,ds,key,p):
    started=perf_counter()
    prefix=f'{ds}/{key}/{p}'
    old_path=C1/prefix/'choices.json'
    digest=sha(old_path)
    assert digest==read(C1/'frozen.json')[prefix]
    previous=read(old_path)
    names=previous['names']
    tr,_,half,samp,reg=c.resolve(source,ds,key,p)
    q=np.load(c.P1/prefix/'q.npy',mmap_mode='r')
    assert sha(c.P1/prefix/'q.npy')==previous['q_sha256']
    assert previous['n']==len(tr) and previous['n_a']==int(half.sum())
    assert previous['sampling']==samp['indices_sha256'] and previous['halves']==reg['digest']
    assert previous['source_split']==samp['split_sha256']
    seed=previous['seed']
    assert key==str(seed)+'_'+str(previous['fold']) and previous['ds']==ds and p==previous['p']
    labels=np.load(source/ds/'y.npy',mmap_mode='r')[tr]
    meta=read(source/ds/'registry.json')
    data=np.load(source/ds/'data.npy',mmap_mode='r')
    raw=np.ascontiguousarray(data[np.ix_([meta['names'].index(f) for f in names],tr)])
    used,check,_=audit_encoding(raw,names,np.arange(len(tr)),np.array([],int))
    assert used==names and np.array_equal(q,check)
    del check
    lib=c.lib_for(OUT)
    order=read(c.P1/prefix/'fit.json')['order']
    result={k:v for k,v in previous.items() if k not in ('cases','seconds')}
    result.update(c1_digest=digest,cases={})
    cases={}
    for k in map(str,c.BUDGETS):
        old=previous['cases'][k]
        assert old['prefix']==order[:int(k)-1]
        s=[names.index(v) for v in old['prefix']]
        u=[j for j in range(len(q)) if j not in s]
        assert [names[j] for j in u]==old['candidates']
        full,detail=profile(q,None,labels,None,s,u,None,seed,lib,old['full'])
        assert detail['old_stops']==old['stops']
        cases[k]=s,u,full,{},dict(full=detail)
    for side,mask in (('A',half),('B',~half)):
        qa,sv,available=c.inner_codes(raw,names,np.flatnonzero(mask),np.flatnonzero(~mask))
        assert sv.min()>=-1 and sv.max()<255
        for k,(s,u,full,inner,traces) in cases.items():
            old=previous['cases'][k]
            inner[side],traces[side]=profile(qa,sv,labels[mask],labels[~mask],s,u,available,seed,
                                              lib,old['inner'][side])
        del qa,sv
    for k,(s,u,full,inner,traces) in cases.items():
        old=previous['cases'][k]
        methods={m:old['methods'][m] for m in METHODS if m in old['methods']}
        diagnostics={}
        for family in NEW:
            raw_score=full[family]['fit']
            cross=c.combine([inner[t][family] for t in ('A','B')])
            diagnostics[family]=c.plain(cross)
            # Choose the primary winner before even loading the reference joint vector.
            i,ties,best=c.winner(raw_score)
            methods[family]=dict(field=old['candidates'][i],score=best,ties=ties)
            other=c.rescore(family,raw_score,cross,np.asarray(old['joint']))
            for m,v in other.items():
                if m==family:
                    continue
                j,num,val=c.winner(v)
                methods[m]=dict(field=old['candidates'][j],score=val,ties=num)
        assert set(methods)==set(METHODS)
        result['cases'][k]=dict(prefix=old['prefix'],candidates=old['candidates'],methods=methods,
            full={f:c.plain(v) for f,v in full.items()},diagnostic=diagnostics,traces=traces,
            inner={t:{m:c.plain(v) for m,v in subset.items()} for t,subset in inner.items()})
    result['seconds']=perf_counter()-started
    save(OUT/prefix/'choices.json',result)
    print('selected',prefix,round(result['seconds'],2),flush=True)

def run(smoke=False):
    jobs=int(os.environ.get('G1_JOBS','24'))
    assert not (OUT/'config.json').exists() and jobs>0 and 'IFFS_OUT' in os.environ
    print('G1',OUT,'jobs',jobs,'smoke',smoke,flush=True)
    cfg=c.config(jobs,smoke)
    old=read(C1/'config.json')
    assert sha(C1/'frozen.json')==C1_LOCK and read(C1/'done.json')['fits']==150
    assert all(cfg['sha256'][k]==h for k,h in old['sha256'].items() if k!='scripts/run_a100.sh')
    for k in ('source','p1','p2','p1_config','p2_config','data','params','options','budgets',
              'numpy','python','pandas','sklearn'):
        assert cfg[k]==old[k],k
    files=['scripts/g1_balls.py','scripts/g1_generation.py','docs/g1_generation.md','tests/test_g1_generation.py']
    cfg['sha256'].update({f:sha(Path(f)) for f in files})
    cfg.update(methods=list(METHODS),c1=str(C1),c1_lock=C1_LOCK,c1_config=sha(C1/'config.json'),
               c1_export=sha(C1/'derived.json.gz'),sse_tol=SSE_TOL)
    assert cfg['c1_export']=='7738d0044ee9d263aa7dc8271c4ae6d9f10a2a0ea9aac1a3b19ed5b9f0d7ac3d'
    save(OUT/'config.json',cfg)
    source=Path(cfg['source'])
    subprocess.run(['g++','-O3','-shared','-fPIC','scripts/safe_counts.cpp','-o',str(OUT/'counts.so')],check=True)
    elapsed={}
    def stage(label,job,tasks,limit):
        t=perf_counter()
        print('begin',label,len(tasks),flush=True)
        Parallel(n_jobs=min(jobs,limit,len(tasks)),batch_size=1)(delayed(job)(source,*task) for task in tasks)
        elapsed[label]=perf_counter()-t
        print('end',label,round(elapsed[label],2),flush=True)
    tasks=c.get_tasks(cfg)
    tasks.sort(key=lambda t:-(5 if t[0]=='X' else 1)*t[2])
    stage('selection',select_job,tasks,20)
    frozen={}
    models=[]
    for ds,key,p in tasks:
        path=OUT/ds/key/str(p)
        original=read(source/ds/'registry.json')['names']
        frozen[str(path.relative_to(OUT))]=sha(path/'choices.json')
        choices=read(path/'choices.json')['cases']
        tags={c.field_tag(original,v,m) for v in choices.values() for m in METHODS}
        models.extend((ds,key,p,tag) for tag in sorted(tags))
    save(OUT/'frozen.json',frozen)
    stage('outer_probes',c.held_diagnostic,tasks,18)
    models.sort(key=lambda t:-(5 if t[0]=='X' else 1)*(t[2]+15)*(1+t[3].count('-')))
    stage('outer_rf',c.eval_job,models,jobs)
    assert all(sha(OUT/name/'choices.json')==h for name,h in frozen.items())
    matched=prior=0
    for ds,key,p,tag in models:
        path=Path(ds)/key/str(p)/'eval'/(tag+'.json')
        new=read(OUT/path)
        prior+=int(new['prior'])
        if (C1/path).is_file():
            old=read(C1/path)
            assert new['cols']==old['cols'] and new['cm']==old['cm']
            matched+=1
    counts=dict(fits=len(tasks),prefixes=2*len(tasks),records=2*len(tasks)*len(METHODS),
                models=len(models),matched_p1=prior,matched_c1=matched,elapsed=elapsed)
    save(OUT/'done.json',counts)
    print('complete',counts,flush=True)


def export(root):
    cfg=read(root/'config.json')
    assert all(sha(Path(f))==h for f,h in cfg['sha256'].items())
    bundle={name:read(root/name) for name in ('config.json','done.json','frozen.json')}
    entries={}
    n=0
    for ds,key,p in c.get_tasks(cfg):
        base=f'{ds}/{key}/{p}'
        path=root/base
        assert sha(path/'choices.json')==bundle['frozen.json'][base]
        rec=read(path/'choices.json')
        original=read(Path(cfg['source'])/ds/'registry.json')['names']
        meta=read(c.P1/ds/key/'sample.json')
        links={k:{m:c.field_tag(original,v,m) for m in METHODS} for k,v in rec['cases'].items()}
        models={t:read(path/'eval'/(t+'.json')) for t in sorted({t for d in links.values() for t in d.values()})}
        n+=len(models)
        entries[base]=dict(choices=rec,held=read(path/'held.json'),links=links,models=models,
                           rare=meta['rare'],counts=meta['test_counts'],original=original)
    bundle['folders']=entries
    assert n==bundle['done.json']['models']
    data=json.dumps(bundle,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()
    out=root/'derived.json.gz'
    out.write_bytes(gzip.compress(data,compresslevel=5,mtime=0))
    print('exported',len(entries),n,out,sha(out),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--export',type=Path)
    a=ap.parse_args()
    if not __debug__:
        ap.error('assertions required')
    if a.export:
        export(a.export)
    else:
        run(a.smoke)

