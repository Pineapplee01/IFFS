"""Paired validation only. No test predictions or test-based tuning."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from threadpoolctl import threadpool_limits
from data_io import load_bundle, file_hash
from gbfs.balls import Grouping
from gbfs.information import scores, filter_ranking, global_bins, conditional_entropy
from gbfs.protocol import fit_rows
from gbfs.reporting import assess
from gbfs.selector import LocalSelector

OPTIONS = dict(min_leaf=32, purity_limit=.93, max_depth=10, max_iter=15)
SEEDS = [17,37,47,57,67,77,87,97,107,117]


def joint_rank(X, y, k):
    # Joint discrete CMI, using the same global bins as CMIM.
    codes = global_bins(X)
    group = np.zeros(len(y), dtype=int)
    order = []
    for _ in range(k):
        best = min((conditional_entropy(y, 10*group + codes[:,j], int(y.max()+1)), j)
                   for j in range(X.shape[1]) if j not in order)
        order.append(best[1])
        group = np.unique(10*group + codes[:,best[1]], return_inverse=True)[1]
    return order


def study(bundle, out):
    out.mkdir(parents=True, exist_ok=False)
    names = list(bundle.feature_names)
    rare = np.argsort(np.bincount(bundle.y_train)[1:], kind='stable')[:3]+1
    rows, traces, per_class = [], [], []
    meta = dict(seeds=SEEDS, options=OPTIONS, fingerprint=bundle.fingerprint,
                sklearn=sklearn.__version__, train_fraction=.8, trees=64, k=5,
                split='validation', column_order='original', script_sha256=file_hash(Path(__file__)))
    (out/'protocol.json').write_text(json.dumps(meta, indent=2), encoding='utf8')
    for seed in SEEDS:
        ids = fit_rows(bundle.y_train, .8, seed)
        X, y = bundle.X_train[ids], bundle.y_train[ids]
        cache = {}

        def evaluate(method, order, groups=None):
            cols = tuple(sorted(order))
            if cols not in cache:
                clf = RandomForestClassifier(n_estimators=64, n_jobs=1, random_state=seed,
                                             class_weight='balanced').fit(X[:,cols], y)
                pred = clf.predict(bundle.X_val[:,cols])
                cache[cols] = assess(bundle.y_val, pred, bundle.class_names, rare)
            metrics, classes, _ = cache[cols]
            per_class.extend(dict(seed=seed, method=method, **c) for c in classes)
            rows.append(dict(seed=seed, method=method, groups=groups,
                             fields='|'.join(names[i] for i in order), **metrics))

        anchor = filter_ranking(X,y,4,'cmim')
        for mode in ('gain','bic'):
            for kind in ('purity','equal_m'):
                method = mode if kind=='purity' else 'kmeans_'+mode
                sel = LocalSelector(5,kind,True,seed,purity_mode=mode,**OPTIONS).fit(X,y,names)
                evaluate(method, sel.selected_, sel.history_[-1]['groups'])
                traces.extend(dict(seed=seed,method=method,**h) for h in sel.history_)
                # Single-step probe, same four fields and same M for both geometries.
                Z = X[:,anchor]
                tree = Grouping(kind,dict(**OPTIONS,purity_mode=mode),seed).fit(Z,y)
                g = tree.predict(Z)
                m = len(np.unique(g))
                if m != tree.tree.n_leaves:
                    raise ValueError('Empty group: cannot claim matched group count')
                values,_,_ = scores(X,y,g,anchor)
                chosen = max(values, key=lambda v:v[2])[0]
                evaluate('fixed_'+method, anchor+[chosen], m)
                if kind=='purity':
                    random_g = np.random.default_rng(seed).permutation(g)
                    v,_,_ = scores(X,y,random_g,anchor)
                    evaluate('fixed_random_'+mode, anchor+[max(v,key=lambda t:t[2])[0]], m)

        geo = LocalSelector(5,'geometry',True,seed,**OPTIONS).fit(X,y,names)
        evaluate('geometry',geo.selected_,geo.history_[-1]['groups'])
        evaluate('global_mi', filter_ranking(X,y,5,'global_mi'))
        evaluate('cmim', filter_ranking(X,y,5,'cmim'))
        evaluate('joint', joint_rank(X,y,5))
        evaluate('all', list(range(len(names))))
        print(out,seed,flush=True)
    results = pd.DataFrame(rows)
    results.to_csv(out/'validation.csv',index=False)
    pd.DataFrame(traces).to_csv(out/'steps.csv', index=False)
    pd.DataFrame(per_class).to_csv(out/'classes.csv',index=False)
    summary = results.groupby('method').agg(f1=('macro_f1','mean'),sd=('macro_f1','std'),
               groups=('groups','mean'),rare=('rare_attack_macro_recall','mean'),
               far=('normal_far','mean'),attack=('attack_recall','mean'))
    summary.to_csv(out/'summary.csv')
    print(summary.round(5))
    pivot = results.pivot(index='seed', columns='method',values='macro_f1')
    paired = []
    for a,b in [('bic','gain'), ('bic','cmim'), ('bic','geometry'), ('bic','joint')]+[
            (prefix+mode,prefix+control+mode)
            for prefix in ('','fixed_') for mode in ('gain','bic')
            for control in (('kmeans_','random_') if prefix else ('kmeans_',))]:
        diff = pivot[a]-pivot[b]
        paired.append(dict(method=a,control=b,mean=diff.mean(),median=diff.median(),
                           win=(diff>0).sum(),tie=(diff==0).sum(),loss=(diff<0).sum()))
    pd.DataFrame(paired).to_csv(out/'paired.csv',index=False)


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('bundle',type=Path)
    p.add_argument('out',type=Path)
    args=p.parse_args()
    with threadpool_limits(limits=1):
        study(load_bundle(args.bundle),args.out)
