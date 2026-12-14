"""Compare binary and quantile encoding on identical CMIM prefixes and partitions."""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from data_io import load_bundle
from gbfs.balls import Grouping
from gbfs.information import scores, global_bins, filter_ranking
from gbfs.protocol import fit_rows
from scripts.budget_followup import SEEDS, OPTIONS, BUDGETS, OUT


def check(seed):
    b = load_bundle('data/pilot19/bundle')
    ids = fit_rows(b.y_train,.8,seed)
    X,y = b.X_train[ids],b.y_train[ids]
    cmim = filter_ranking(X,y,max(BUDGETS),'cmim')
    codes = global_bins(X)
    rows = []
    for k in BUDGETS:
        chosen = cmim[:k-1]
        Z = X[:,chosen]
        for kind in ('purity','equal_m'):
            tree = Grouping(kind,dict(**OPTIONS,purity_mode='gain'),seed).fit(Z,y)
            g = tree.predict(Z)
            for enc,code in [('binary',None),('quantile',codes)]:
                vals,_,_ = scores(X,y,g,chosen,candidate_codes=code)
                top = max(s for j,r,s in vals)
                field = next(j for j,r,s in vals if s>=top-1e-12)
                rows.append(dict(seed=seed,k=k,encoding=enc,method='fixed_'+kind,
                                 last=b.feature_names[field],groups=len(np.unique(g))))
    return rows


if __name__=='__main__':
    with parallel_config(backend='loky',inner_max_num_threads=1):
        trials = Parallel(n_jobs=5)(delayed(check)(s) for s in SEEDS)
    df = pd.DataFrame([r for batch in trials for r in batch])
    keys = ['seed','k','method']
    ref = pd.read_csv(OUT/'budgets.csv').set_index(keys)
    q = df.query("encoding=='quantile'").set_index(keys)
    assert (ref.loc[q.index,'last']==q['last']).all()
    wide = df.pivot(index=['encoding','k','seed'],columns='method',values='last')
    print(wide.fixed_purity.eq(wide.fixed_equal_m).groupby(level=[0,1]).sum())
    df.to_csv(OUT/'prefix.csv',index=False,mode='x')
