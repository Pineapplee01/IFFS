"""Replay only the already published synthetic gain vs K-means comparison."""
from pathlib import Path
import argparse
import json
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from data_io import load_bundle
from gbfs.protocol import fit_rows, ids_hash


def replay(history, out):
    b = load_bundle('data/demo')
    meta = json.loads((history/'run_meta.json').read_text(encoding='utf8'))
    if b.fingerprint != meta['dataset_fingerprint']:
        raise ValueError('Wrong demo data')
    old = pd.read_csv(history/'result.csv').set_index(['seed','method','split'])
    rows = []
    for info in meta['models']:
        seed, method = info['seed'], info['method']
        if method not in ('gb_purity','gb_equal_m'):
            continue
        ids = fit_rows(b.y_train,meta['config']['train_fraction'],seed)
        subset = next(row for row in meta['fit_subsets'] if row['seed']==seed)
        if ids_hash(b.train_ids[ids]) != subset['fit_ids_sha256']:
            raise ValueError('Training subset mismatch')
        for order in ('rank','original'):
            cols = info['indices'] if order=='rank' else sorted(info['indices'])
            forest = RandomForestClassifier(n_estimators=meta['config']['n_trees'],
                     class_weight='balanced',random_state=seed,n_jobs=1)
            forest.fit(b.X_train[ids][:,cols],b.y_train[ids])
            for role,X,y in [('validation',b.X_val,b.y_val),('test',b.X_test,b.y_test)]:
                score = f1_score(y,forest.predict(X[:,cols]),average='macro')
                rows.append(dict(seed=seed,method=method,order=order,split=role,
                                 f1=score,previous=old.loc[(seed,method,role),'macro_f1']))
    result = pd.DataFrame(rows)
    result.to_csv(out,mode='x',index=False)
    baseline = result[result.order=='rank']
    print('Maximum replay error', (baseline.f1-baseline.previous).abs().max())
    print(result.groupby(['split','order','method']).f1.mean())


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('history',type=Path)
    p.add_argument('out',type=Path)
    args = p.parse_args()
    replay(args.history,args.out)
