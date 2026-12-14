"""Fit on train, report on validation; a separate command evaluates frozen artifacts."""
from __future__ import annotations
import json, os, platform, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path
import joblib, numpy as np, pandas as pd, scipy, sklearn
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestClassifier
from threadpoolctl import threadpool_limits
from .protocol import fit_rows, descriptor, load_fsnid
from .balls import BallTree
from .information import filter_ranking
from .selector import LocalSelector
from .reporting import assess


DEFAULT = dict(seeds=[17,37], train_fraction=.8, fallback_k=5, min_leaf=32, candidate_encoding='binary',
               purity_limit=.93, purity_mode="gain", min_gini_drop=.01, max_depth=10, n_trees=64, n_jobs=1,
               max_iter=15, model_order="rank", methods=["gb_purity","gb_geometry","gb_equal_m","gb_no_redundancy",
                                     "global_mi","cmim","all_features"])


def configuration(path):
    user=json.loads(Path(path).read_text(encoding='utf-8')) if path else {}
    unknown=set(user)-DEFAULT.keys()
    if unknown: raise ValueError(f"unknown config keys: {unknown}")
    c={**DEFAULT,**user}
    if not c['seeds'] or len(set(c['seeds']))!=len(c['seeds']): raise ValueError("duplicate/no seeds")
    if len(set(c['methods']))!=len(c['methods']) or not c['methods'] or not set(c['methods'])<=set(DEFAULT['methods']):
        raise ValueError("unknown/duplicate/empty methods")
    if int(c['fallback_k'])<1: raise ValueError("fallback_k must be positive")
    if c['purity_mode'] not in BallTree.MODES: raise ValueError(f"purity_mode must be one of {BallTree.MODES}")
    if not 0 <= c['min_gini_drop'] <= 1: raise ValueError("min_gini_drop must be in [0,1]")
    if c['candidate_encoding'] not in ('binary','quantile'):
        raise ValueError("candidate_encoding must be binary or quantile")
    if c['model_order'] not in ('rank', 'original'):
        raise ValueError("model_order must be rank or original")
    return c


def write_json(path,obj):
    Path(path).write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf-8')


def revision():
    root=Path(__file__).resolve().parents[1]
    if not (root/'.git').exists(): return os.environ.get("GIT_COMMIT","not-set")
    p=subprocess.run(["git","-C",str(root),"rev-parse","HEAD"],capture_output=True,text=True)
    return p.stdout.strip() if p.returncode==0 else "not-set"


def save_rows(path,rows,columns=None):
    pd.DataFrame(rows,columns=columns).to_csv(path,index=False)


def record(model, X, y, names, meta, rare, split, outputs):
    pred=model.predict(X)
    vals, classes, cm = assess(y,pred,names,rare)
    base=dict(seed=meta['seed'], method=meta['method'], split=split, k=len(meta['indices']))
    outputs['result'].append({**base,**vals,'selection_seconds':meta['selection_seconds'],
                             'budget_source':meta['budget_source']})
    outputs['per_class'].extend([{**base,**c} for c in classes])
    for i,t in enumerate(names):
        for j,p in enumerate(names): outputs['confusion'].append({**base,'truth':t,'prediction':p,'n':int(cm[i,j])})


def aggregate(out):
    dat=pd.read_csv(out/'result.csv'); m=['macro_f1','attack_recall','normal_far','rare_attack_macro_recall']
    summary=dat.groupby(['split','method'])[m].agg(['mean','std','count'])
    summary.columns=['_'.join(v) for v in summary.columns]; summary.to_csv(out/'summary.csv')
    paired=[]
    for split,df in dat.groupby('split'):
        pivot=df.pivot(index='seed',columns='method',values='macro_f1')
        if 'gb_purity' not in pivot: continue
        for col in pivot.columns:
            if col=='gb_purity' or col=='all_features': continue
            diff=(pivot.gb_purity-pivot[col]).dropna().to_numpy()
            if not len(diff): continue
            lo,hi=(np.nan,np.nan); pvalue=np.nan
            if len(diff)>=2:
                rng=np.random.default_rng(44)
                boot=np.median(rng.choice(diff,size=(3000,len(diff)),replace=True),axis=1)
                lo,hi=np.quantile(boot,[.025,.975])
                pvalue=1. if np.all(diff==0) else float(wilcoxon(diff).pvalue)
            paired.append(dict(split=split,against=col,n=len(diff),median_diff=float(np.median(diff)),
                               ci_low=lo,ci_high=hi,wilcoxon_two_sided=pvalue))
    save_rows(out/'paired.csv',paired,['split','against','n','median_diff','ci_low','ci_high','wilcoxon_two_sided'])


def fit(bundle,cfg,out,fsnid=None,sfs=None):
    out=Path(out)
    if out.exists() and any(out.iterdir()): raise ValueError(f"output must be new or empty: {out}")
    out.mkdir(parents=True,exist_ok=True); (out/'models').mkdir(); (out/'fsnid').mkdir()
    names=list(bundle.feature_names); classes=list(bundle.class_names)
    if bundle.normal_id!=0 or len(classes)<2: raise ValueError("expected normal class=0, plus attack classes")
    if not fsnid and cfg['fallback_k']>len(names): raise ValueError("fallback_k exceeds feature count")
    counts=np.bincount(bundle.y_train,minlength=len(classes))
    rare=(np.argsort(counts[1:],kind='stable')[:3]+1).tolist()
    outputs={t:[] for t in ('result','per_class','confusion')}
    fields, hist, candidates, local=[],[],[],[]
    meta=dict(config=cfg,dataset_fingerprint=bundle.fingerprint,class_names=classes,feature_names=names,
              rare_ids=rare,fit_subsets=[], models=[],test_evaluated=False,
              package_versions={"python":platform.python_version(),"sklearn":sklearn.__version__,
                              "numpy":np.__version__,"pandas":pd.__version__,"scipy":scipy.__version__},
              commit=revision(),utc=datetime.now(timezone.utc).isoformat(),
              argv=list(sys.argv),budget_mode='imported_fsnid' if fsnid else 'fixed_fallback',
              score_unit='bit', split_protocol='prepared bundle; stratified train subsampling only')
    tstart=time.perf_counter()
    for seed in cfg['seeds']:
        ids=fit_rows(bundle.y_train,cfg['train_fraction'],seed)
        X,y=bundle.X_train[ids],bundle.y_train[ids]
        subset=descriptor(bundle,ids,seed);subsetmeta={**subset,'n':len(ids)}
        if fsnid:
            chosen_f, manifest=load_fsnid(fsnid,subset,names)
            k=len(chosen_f);write_json(out/'fsnid'/f'seed_{seed}.json',manifest)
        else:
            chosen_f=[];k=cfg['fallback_k']
        chosen_sfs=[]
        if sfs:
            chosen_sfs, doc_sfs=load_fsnid(sfs,subset,names)
            if len(chosen_sfs)!=k: raise ValueError("SFS-GBC manifest must contain exactly k0 original feature names")
            (out/'sfs_gbc').mkdir(exist_ok=True)
            write_json(out/'sfs_gbc'/f'seed_{seed}.json',doc_sfs)
        subsetmeta['k0']=k;meta['fit_subsets'].append(subsetmeta)
        for method in cfg['methods']+(['fsnid_imported'] if fsnid else [])+(['sfs_gbc_imported'] if sfs else []):
            start=time.perf_counter(); sel=None; calc_elapsed=True
            if method.startswith('gb_'):
                group={'gb_purity':'purity','gb_geometry':'geometry','gb_equal_m':'equal_m',
                       'gb_no_redundancy':'purity'}[method]
                sel=LocalSelector(k,grouping=group,redundancy=method!='gb_no_redundancy',seed=seed,
                                  candidate_encoding=cfg.get('candidate_encoding','binary'),
                                  min_gini_drop=cfg.get('min_gini_drop',.01),
                                  **{key:cfg[key] for key in ('min_leaf','purity_limit','purity_mode',
                                                              'max_depth','max_iter')})
                sel.fit(X,y,names); chosen=sel.selected_
            elif method in ('cmim','global_mi'): chosen=filter_ranking(X,y,k,method)
            elif method=='all_features': chosen=list(range(len(names)))
            else: chosen=chosen_f if method=='fsnid_imported' else chosen_sfs;calc_elapsed=False
            elapsed=time.perf_counter()-start if calc_elapsed else None
            model=RandomForestClassifier(n_estimators=cfg['n_trees'],n_jobs=cfg['n_jobs'],random_state=seed,
                                         class_weight='balanced')
            # Preserve the selector trajectory for interpretation. Canonicalize
            # only the model input so identical sets get identical RF draws.
            model_cols = sorted(chosen) if cfg.get('model_order') == 'original' else chosen
            model.fit(X[:,model_cols],y)
            modelpath=f'models/{seed}_{method}.joblib';joblib.dump(model,out/modelpath,compress=3)
            info=dict(seed=seed,method=method,indices=model_cols,features=[names[j] for j in model_cols],
                      file=modelpath,selection_seconds=elapsed,budget_source=meta['budget_mode'])
            meta['models'].append(info)
            fields.extend(dict(seed=seed,method=method,rank=r+1,field=names[j]) for r,j in enumerate(chosen))
            if sel:
                hist.extend(dict(seed=seed,method=method,**r) for r in sel.history_)
                if method=='gb_purity':
                    candidates.extend(dict(seed=seed,**r) for r in sel.candidates_)
                    for split,Xd,yd in [('train',X,y),('validation',bundle.X_val,bundle.y_val)]:
                        local = [dict(seed=seed,**r) for r in sel.local_counts(Xd,yd,classes,split)]
                        loc=out/'local_counts.csv'
                        pd.DataFrame(local).to_csv(loc,mode='a',header=not loc.exists(),index=False)
            record(model,bundle.X_val[:,model_cols],bundle.y_val,classes,info,rare,'validation',outputs)
    for key,rows in outputs.items(): save_rows(out/f'{key}.csv',rows)
    save_rows(out/'fields.csv',fields)
    save_rows(out/'trajectory.csv',hist,['seed','method','step','field','groups','mixed_fraction',
        'residual_entropy','raw_gain','score','n_leaves','stop_rule','supervised_stops',
        'size_stops','depth_stops','nosplit_stops'])
    save_rows(out/'candidate_scores.csv',candidates,['seed','step','field','raw_gain','score'])
    if not (out/'local_counts.csv').exists(): save_rows(out/'local_counts.csv',[],['seed','step','field','split','ball','threshold','side','label','count'])
    meta['fit_seconds']=time.perf_counter()-tstart
    write_json(out/'run_meta.json',meta);aggregate(out)


def check_bundle(bundle,meta):
    if (bundle.fingerprint!=meta['dataset_fingerprint'] or list(bundle.feature_names)!=meta['feature_names']
        or list(bundle.class_names)!=meta['class_names']): raise ValueError("different prepared bundle or column order")


def evaluate(bundle,out):
    out=Path(out);m=json.loads((out/'run_meta.json').read_text(encoding='utf-8'))
    check_bundle(bundle,m)
    if m['test_evaluated']: raise ValueError("this frozen run was already evaluated on test")
    outputs={t:[] for t in ('result','per_class','confusion')}
    for info in m['models']:
        model=joblib.load(out/info['file'])
        record(model,bundle.X_test[:,info['indices']],bundle.y_test,m['class_names'],info,
               m['rare_ids'],'test',outputs)
    for key,rows in outputs.items():
        table=out/f'{key}.csv';pd.concat([pd.read_csv(table),pd.DataFrame(rows)],ignore_index=True).to_csv(table,index=False)
    m['test_evaluated']=True; write_json(out/'run_meta.json',m);aggregate(out)
