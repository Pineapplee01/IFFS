"""Training-only adaptive binning and within-stratum null correction. Validation only."""
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from sklearn.ensemble import RandomForestClassifier
from data_io import load_bundle
from gbfs.balls import Grouping
from gbfs.information import conditional_entropy, global_bins, filter_ranking
from gbfs.reporting import assess
from gbfs.protocol import fit_rows
from scripts.granularity_study import SEEDS, OPTIONS


def adaptive_codes(X, group):
    codes = np.empty(X.shape,dtype=int)
    for g,n in enumerate(np.bincount(group)):
        rows = group==g
        bins = int(np.clip(np.sqrt(n/8),2,10))
        codes[rows] = global_bins(X[rows],bins=bins)
    return codes


def aligned_scores(codes, y, groups, chosen, rng, repeats):
    """Same coding on both sides. Subtract mean null CMI before the minimum."""
    C = int(y.max()+1)
    candidates = [j for j in range(codes.shape[1]) if j not in chosen]
    result = np.full(codes.shape[1],np.inf)
    result[chosen] = -np.inf
    for i in chosen:
        condition = 10*groups+codes[:,i]
        cond = np.unique(condition,return_inverse=True)[1]
        h = conditional_entropy(y,cond,C)
        order = np.argsort(cond,kind='stable')
        nulls = []
        for _ in range(repeats):
            # Assign permuted labels only within exact (ball, control code) cells.
            perm = np.empty_like(y)
            perm[order] = y[np.lexsort((rng.random(len(y)),cond))]
            nulls.append(perm)
        for j in candidates:
            cells = 10*cond+codes[:,j]
            before = np.mean([conditional_entropy(p,cells,C) for p in nulls]) if repeats else h
            score = max(0.,before-conditional_entropy(y,cells,C))
            result[j] = min(result[j],score)
    return result


def trial(seed):
    b = load_bundle('data/pilot19/bundle')
    ids = fit_rows(b.y_train,.8,seed)
    X,y = b.X_train[ids],b.y_train[ids]
    rare = np.argsort(np.bincount(b.y_train)[1:],kind='stable')[:3]+1
    rows = []
    for adaptive in [False,True]:
        for repeats in [0,5]:
            rng = np.random.default_rng(seed)
            chosen = filter_ranking(X,y,1,'global_mi')
            for step in range(2,6):
                Z = X[:,chosen]
                groups = Grouping('purity',dict(**OPTIONS,purity_mode='gain'),seed).fit(Z,y).predict(Z)
                codes = adaptive_codes(X,groups) if adaptive else global_bins(X)
                vals = aligned_scores(codes,y,groups,chosen,rng,repeats)
                chosen.append(int(np.argmax(vals)))
            cols = sorted(chosen)
            forest = RandomForestClassifier(n_estimators=64,random_state=seed,n_jobs=1,
                        class_weight='balanced').fit(X[:,cols],y)
            result = assess(b.y_val,forest.predict(b.X_val[:,cols]),b.class_names,rare)[0]
            rows.append(dict(seed=seed,adaptive=adaptive,permutations=repeats,
                             fields='|'.join(b.feature_names[j] for j in chosen),**result))
    print('encoding',seed,flush=True)
    return rows


if __name__=='__main__':
    with parallel_config(backend='loky',inner_max_num_threads=1):
        results = Parallel(n_jobs=4)(delayed(trial)(s) for s in SEEDS)
    df = pd.DataFrame([r for batch in results for r in batch])
    df.to_csv(Path('verified/followup/encoding.csv'),mode='x',index=False)
    print(df.groupby(['adaptive','permutations']).macro_f1.agg(['mean','std']))
