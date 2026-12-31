"""Three group-disjoint outer folds on the two industrial research cohorts."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed, parallel_config
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import StratifiedGroupKFold
from data_io import file_hash
from gbfs.balls import Grouping
from gbfs.information import global_bins, conditional_entropy, filter_ranking
from gbfs.selector import LocalSelector
from gbfs.reporting import assess
from scripts.real_context import edge, COLS
from scripts.xiiotid_smoke import COLS as XC
from scripts.granularity_study import OPTIONS, joint_rank
from scripts.encoding_followup import aligned_scores, adaptive_codes

SEED = 173
BUDGETS = (2,3,5,8,12)


def cohorts():
    src = Path('data/pilot19/sample.csv')
    digest = file_hash(src)
    if digest != '50e56bde845ea8d32dd64145473ca39ede45c61786104a89b0db2db49a2657b9':
        raise ValueError('X-IIoTID sample changed')
    d = pd.read_csv(src,float_precision='round_trip')
    x = d[list(XC)].to_numpy(float)
    g = d.vector_group.to_numpy()
    yield 'X-IIoTID', x, d.class1.to_numpy(), g, list(XC), dict(sample_sha256=digest)
    x,y,g,meta = edge()
    yield 'Edge-IIoTset', x, np.array(meta['classes'])[y], g, COLS, meta


def folds(x,y,g):
    coverage = np.zeros(len(y),int)
    pairs = list(StratifiedGroupKFold(3,shuffle=True,random_state=SEED).split(x,y,g))
    for tr,te in pairs:
        assert not np.intersect1d(g[tr],g[te]).size
        assert len(np.unique(y[tr]))==len(np.unique(y[te]))==len(np.unique(y))
        coverage[te] += 1
    assert np.all(coverage==1)
    return pairs


def transform(x,tr,te):
    med = np.nanmedian(x[tr],axis=0)
    assert np.isfinite(med).all()
    a,b = [np.where(np.isfinite(x[ix]),x[ix],med) for ix in (tr,te)]
    scaler = MinMaxScaler().fit(a)
    return scaler.transform(a),scaler.transform(b)


def trial(name,x,y,g,names,labels,i,tr,te,robust=False,*,methods=None,budgets=BUDGETS,evaluator=None):
    seed = SEED+i
    A,B = transform(x,tr,te)
    space = A
    if robust:
        low,mid,high = np.nanpercentile(x[tr],[25,50,75],axis=0)
        scale = np.where(high-low<1e-8,1.,high-low)
        space = np.clip((np.where(np.isfinite(x[tr]),x[tr],mid)-mid)/scale,-8,8)
    yt = y[tr]
    rare = 1+np.argsort(np.bincount(yt)[1:],kind='stable')[:3]
    q = global_bins(A)
    rows,per,trace,cache = [],[],[],{}
    def want(tag):
        return methods is None or tag in methods
    def report(tag,order,ks=budgets):
        for k in ks:
            cols = order[:k]
            key = tuple(sorted(cols))
            assert len(set(key))==k
            if key not in cache and evaluator is not None:
                cache[key] = evaluator(key,A,B,yt,y[te],labels,rare,seed)
            if key not in cache:
                rf = RandomForestClassifier(n_estimators=64,class_weight='balanced',random_state=seed,n_jobs=1)
                pred = rf.fit(A[:,key],yt).predict(B[:,key])
                cache[key] = assess(y[te],pred,labels,rare)
            scores,classes,_ = cache[key]
            common = dict(dataset=name,fold=i,method=tag,k=k)
            rows.append(dict(**common,fields='|'.join(names[j] for j in cols),**scores))
            if k==5 or tag=='all':
                per.extend(dict(**common,**v) for v in classes)
    limit = max(budgets)
    if want('all'):
        report('all',list(range(len(names))),[len(names)])
    cmim = filter_ranking(A,yt,limit,'cmim') if want('CMIM') or any(
        m.startswith('fixed_') for m in (methods or [])) else filter_ranking(A,yt,1,'global_mi')
    if want('CMIM'):
        report('CMIM',cmim)
    if want('MI'):
        report('MI',filter_ranking(A,yt,limit,'global_mi'))
    if want('joint'):
        report('joint',joint_rank(A,yt,limit))
    for tag,mode in ([] if robust else [('V0','absolute'),('V1','gain'),('V2','bic'),('V3','gini'),('V4','gain')]):
        if not want(tag):
            continue
        sel = LocalSelector(limit,seed=seed,purity_mode=mode,**OPTIONS,
                            candidate_encoding='quantile' if tag=='V4' else 'binary').fit(A,yt,names)
        report(tag,sel.selected_)
    for tag in ['V5','V6','V7','V7_corrected','geometry','equal_m','random','absolute','gini','bic','no_control',
                'fixed_V5','fixed_geometry','fixed_equal_m','fixed_random']:
        if not want(tag):
            continue
        fixed = tag.startswith('fixed_')
        kind = tag.removeprefix('fixed_')
        mode = kind if kind in ('absolute','gini','bic') else 'gain'
        grouping = kind if kind in ('equal_m','geometry') else 'purity'
        rng = np.random.default_rng(seed)
        chosen = cmim[:4] if fixed else cmim[:1]
        while len(chosen)<(5 if fixed else limit):
            z = space[:,chosen]
            tree = Grouping(grouping,dict(**OPTIONS,purity_mode=mode),seed).fit(z,yt)
            group = tree.predict(z)
            if kind=='random':
                group = np.random.default_rng(seed+len(chosen)).permutation(group)
            codes = adaptive_codes(A,group) if kind.startswith('V7') else q
            h = conditional_entropy(yt,group,len(labels))
            if kind=='no_control':
                vals = np.array([h-conditional_entropy(yt,10*group+c,len(labels))
                                 if j not in chosen else -np.inf for j,c in enumerate(codes.T)])
            else:
                vals = aligned_scores(codes,yt,group,chosen,rng,5 if kind in ('V6','V7_corrected') else 0)
            top = np.flatnonzero(vals>=vals.max()-1e-12)
            j = int(top[0])
            count = np.bincount(group*len(labels)+yt,
                                minlength=(int(group.max())+1)*len(labels)).reshape(-1,len(labels))
            trace.append(dict(dataset=name,fold=i,method=tag,step=len(chosen)+1,field=names[j],
                              groups=len(count),residual_bits=h,mixed_fraction=((count>0).sum(1)[group]>1).mean(),
                              ties=len(top),score=vals[j],candidates=len(names)-len(chosen),
                              rejected_size=tree.tree.stops['no_split'],constant_codes=sum(
                              np.ptp(codes[:,v])==0 for v in range(len(names)) if v not in chosen)))
            chosen.append(j)
        report(tag,chosen,[5] if fixed else budgets)
    hashes = lambda a: pd.util.hash_pandas_object(pd.DataFrame(a),index=False)
    audit = dict(dataset=name,fold=i,train=len(tr),heldout=len(te),overlap=len(set(g[tr])&set(g[te])),
                 vector_match=hashes(B).isin(hashes(A)).mean(),min_support=int(np.bincount(y[te]).min()),
                 rare='|'.join(labels[j] for j in rare))
    print('done',name,i,flush=True)
    return rows,per,trace,[audit]


def main(out,robust):
    out.mkdir(parents=True,exist_ok=False)
    jobs,assignments = [],[]
    meta = dict(seed=SEED,sklearn=sklearn.__version__,numpy=np.__version__,pandas=pd.__version__,
                geometry='robust' if robust else 'minmax')
    for name,x,target,g,names,card in cohorts():
        labels = ['Normal']+sorted(set(target)-{'Normal'})
        y = np.array([labels.index(t) for t in target])
        meta[name] = dict(card=card,features=names,labels=labels,rows=len(y),n_groups=len(np.unique(g)))
        for i,(tr,te) in enumerate(folds(x,y,g),1):
            print(name,i,len(te),np.bincount(y[te]),flush=True)
            assignments.extend((name,int(j),i) for j in te)
            jobs.append(delayed(trial)(name,x,y,g,names,labels,i,tr,te,robust))
    (out/'meta.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    pd.DataFrame(assignments,columns=['dataset','sample_index','fold']).to_csv(out/'splits.csv',index=False)
    with parallel_config(backend='loky',inner_max_num_threads=1):
        results = Parallel(n_jobs=6)(jobs)
    for k,filename in enumerate(['scores','classes','trace','audit']):
        df = pd.DataFrame([row for r in results for row in r[k]])
        df.to_csv(out/(filename+'.csv'),index=False)
    s = pd.read_csv(out/'scores.csv')
    assert not s.duplicated(['dataset','fold','method','k']).any()
    assert s.groupby(['dataset','method','k']).size().eq(3).all()
    summary = s.groupby(['dataset','method','k']).agg(f1=('macro_f1','mean'),sd=('macro_f1','std'),
             rare=('rare_attack_macro_recall','mean'),far=('normal_far','mean'),attack=('attack_recall','mean'))
    summary.to_csv(out/'summary.csv')
    print(summary.reset_index().query("k==5").pivot(index='method',columns='dataset',values='f1').round(5))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=Path('verified/industrial_cv3'))
    parser.add_argument('--robust-geometry',action='store_true')
    args = parser.parse_args()
    main(args.out,args.robust_geometry)
