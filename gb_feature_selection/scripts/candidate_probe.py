"""Exploratory follow-up. Change candidate encoding only, retain gain tree and binary controls."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from threadpoolctl import threadpool_limits
from data_io import load_bundle
from gbfs.balls import Grouping
from gbfs.information import binary_cuts, global_bins, conditional_entropy, filter_ranking, scores
from gbfs.protocol import fit_rows
from gbfs.reporting import assess
from scripts.granularity_study import OPTIONS, SEEDS


def probe(b,out):
    records = []
    names = list(b.feature_names)
    rare = np.argsort(np.bincount(b.y_train)[1:],kind='stable')[:3]+1
    for seed in SEEDS:
        ix = fit_rows(b.y_train,.8,seed)
        X,y = b.X_train[ix], b.y_train[ix]
        bins = global_bins(X)
        nc = int(y.max()+1)
        chosen = filter_ranking(X,y,1,'global_mi')
        for step in range(2,6):
            Z = X[:,chosen]
            g = Grouping('purity',dict(**OPTIONS,purity_mode='gain'),seed).fit(Z,y).predict(Z)
            _,code = binary_cuts(X,g,g.max()+1)
            binary,_,_ = scores(X,y,g,chosen)
            old = max(binary,key=lambda t:t[2])[0]
            controls = [2*g+code[:,j] for j in chosen]
            base = [conditional_entropy(y,c,nc) for c in controls]
            vals = [(j,min(h-conditional_entropy(y,10*c+bins[:,j],nc)
                           for c,h in zip(controls,base)))
                    for j in range(X.shape[1]) if j not in chosen]
            best = max(vals,key=lambda t:t[1])[0]
            records.append(dict(seed=seed,step=step,prefix='|'.join(names[j] for j in chosen),
                                binary=names[old],quantile=names[best]))
            chosen.append(best)
        cols = sorted(chosen)
        clf = RandomForestClassifier(n_estimators=64,class_weight='balanced',
                                     random_state=seed,n_jobs=1).fit(X[:,cols],y)
        metrics,_,_ = assess(b.y_val,clf.predict(b.X_val[:,cols]),b.class_names,rare)
        records[-1].update(metrics)
    df = pd.DataFrame(records)
    df.to_csv(out,index=False,mode='x')
    print(df.groupby(['step','binary','quantile']).size())
    print(df.macro_f1.describe())


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('bundle',type=Path)
    p.add_argument('out',type=Path)
    a = p.parse_args()
    with threadpool_limits(limits=1):
        probe(load_bundle(a.bundle),a.out)
