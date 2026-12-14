"""Validation only. Compare free paths and matched CMIM prefixes."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from joblib import Parallel, delayed, parallel_config
from data_io import load_bundle
from gbfs.balls import Grouping
from gbfs.information import filter_ranking, global_bins, scores
from gbfs.protocol import fit_rows
from gbfs.reporting import assess
from gbfs.selector import LocalSelector
from scripts.granularity_study import OPTIONS, SEEDS, joint_rank

OUT = Path('verified/followup')
BUDGETS = (2,3,5,8,12)


def trial(seed):
    b = load_bundle('data/pilot19/bundle')
    idx = fit_rows(b.y_train,.8,seed)
    X,y = b.X_train[idx],b.y_train[idx]
    names = list(b.feature_names)
    rare = np.argsort(np.bincount(b.y_train)[1:],kind='stable')[:3]+1
    codes = global_bins(X)
    rows,cache = [],{}
    limit = max(BUDGETS)

    def report(method, cols, groups=None):
        key = tuple(sorted(cols))
        if key not in cache:
            model = RandomForestClassifier(n_estimators=64,random_state=seed,n_jobs=1,
                        class_weight='balanced').fit(X[:,key],y)
            cache[key] = assess(b.y_val,model.predict(b.X_val[:,key]),b.class_names,rare)[0]
        rows.append(dict(seed=seed,k=len(cols),method=method,groups=groups,
                         fields='|'.join(names[j] for j in cols),last=names[cols[-1]],**cache[key]))

    cmim = filter_ranking(X,y,limit,'cmim')
    joint = joint_rank(X,y,limit)
    for k in BUDGETS:
        report('joint',joint[:k])
        report('cmim',cmim[:k])
        prefix = cmim[:k-1]
        z = X[:,prefix]
        for kind in ('purity','equal_m'):
            gr = Grouping(kind,dict(**OPTIONS,purity_mode='gain'),seed).fit(z,y)
            g = gr.predict(z)
            assert len(np.unique(g))==gr.tree.n_leaves
            controls = [('fixed_'+kind,g)]
            if kind=='purity':
                controls.append(('fixed_random',np.random.default_rng(seed).permutation(g)))
            for tag,group in controls:
                vals,_,_ = scores(X,y,group,prefix,candidate_codes=codes)
                top = max(s for j,r,s in vals)
                field = next(j for j,r,s in vals if s>=top-1e-12)
                report(tag, prefix+[field],gr.tree.n_leaves)
    for method,kind,mode,enc in [('gain','purity','gain','binary'),
                                 ('gini','purity','gini','binary'),
                                 ('bic','purity','bic','binary'),
                                 ('quantile','purity','gain','quantile'),
                                 ('gini_q','purity','gini','quantile'),
                                 ('kmeans_q','equal_m','gain','quantile'),
                                 ('geometry_q','geometry','gain','quantile')]:
        sel = LocalSelector(limit,kind,True,seed,candidate_encoding=enc,
                            purity_mode=mode,**OPTIONS).fit(X,y,names)
        for k in BUDGETS:
            report(method,sel.selected_[:k],sel.history_[k-1]['groups'])
    print('completed',seed,flush=True)
    return rows


if __name__=='__main__':
    with parallel_config(backend='loky',inner_max_num_threads=1):
        trials = Parallel(n_jobs=6)(delayed(trial)(seed) for seed in SEEDS)
    df = pd.DataFrame([r for trial_rows in trials for r in trial_rows])
    df.to_csv(OUT/'budgets.csv',index=False,mode='x')
    means = df.pivot_table(index='method',columns='k',values='macro_f1')
    means.to_csv(OUT/'budgets_mean.csv')
    print(means.round(5))
    fixed = df[df.method.str.startswith('fixed_')].pivot(index=['k','seed'],columns='method',values='last')
    print(fixed.nunique(axis=1).eq(1).groupby(level=0).sum())
