"""Evaluate the frozen 5e91c34 selection paths once. Run from gb_feature_selection."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from threadpoolctl import threadpool_limits
from data_io import load_bundle
from gbfs.protocol import fit_rows, ids_hash
from gbfs.reporting import assess
from gbfs.experiment import evaluate, check_bundle
from scripts.granularity_study import SEEDS

ARCHIVE = Path('verified/granularity')
RUN = Path('runs/quantile_pilot19')
OUT = Path('verified/followup')
CONTROLS = ['gain','bic','geometry','kmeans_gain','kmeans_bic','cmim','joint','global_mi','all']


def main():
    b = load_bundle('data/pilot19/bundle')
    old = pd.read_csv(ARCHIVE/'pilot19_validation.csv').set_index(['seed','method'])
    frozen = json.loads((RUN/'run_meta.json').read_text(encoding='utf8'))
    check_bundle(b,frozen)
    assert b.fingerprint == '9a6c594edb00696406a35a455d6d6a2199a34507a74c33b9a3f6a1529c7057a8'
    assert not frozen['test_evaluated'] and not (OUT/'test.csv').exists()
    quant = pd.read_csv(ARCHIVE/'pilot19_quantile_result.csv').set_index('seed')
    fields = pd.read_csv(ARCHIVE/'pilot19_quantile_fields.csv')
    names = list(b.feature_names)
    rare = frozen['rare_ids']

    def fit(seed):
        ids = fit_rows(b.y_train,.8,seed)
        ref = next(v for v in frozen['fit_subsets'] if v['seed']==seed)
        assert ids_hash(b.train_ids[ids]) == ref['fit_ids_sha256']
        meta = next(v for v in frozen['models'] if v['seed']==seed)
        assert sorted(meta['features']) == sorted(fields.loc[fields.seed==seed,'field'])
        q = joblib.load(RUN/meta['file'])
        models = {}
        for method in CONTROLS+['quantile']:
            if method=='quantile':
                model,cols,target = q,meta['indices'],quant.loc[seed,'macro_f1']
            else:
                row = old.loc[(seed,method)]
                cols = sorted(names.index(v) for v in row.fields.split('|'))
                target = row.macro_f1
                model = RandomForestClassifier(n_estimators=64,class_weight='balanced',
                        random_state=seed,n_jobs=1).fit(b.X_train[ids][:,cols],b.y_train[ids])
            val = assess(b.y_val,model.predict(b.X_val[:,cols]),b.class_names,rare)[0]
            if abs(val['macro_f1']-target)>1e-12:
                raise ValueError((seed,method,val,target))
            if method!='quantile':
                models[method] = (cols,model)
        return seed,models

    # Validate every reference model before scoring any test rows.
    models = joblib.Parallel(n_jobs=5, prefer='threads')(joblib.delayed(fit)(s) for s in SEEDS)
    print('100 validation scores matched',flush=True)
    evaluate(b,RUN)
    result,classes = [],[]
    for seed,group in models:
        for method,(cols,model) in group.items():
            metrics,per,_ = assess(b.y_test,model.predict(b.X_test[:,cols]),b.class_names,rare)
            result.append(dict(seed=seed,method=method,k=len(cols),**metrics))
            classes.extend(dict(seed=seed,method=method,**r) for r in per)
    for rows,source,dest in [(result,'result','test'),(classes,'per_class','test_classes')]:
        df = pd.DataFrame(rows)
        q = pd.read_csv(RUN/(source+'.csv')).query("split=='test'").assign(method='quantile')
        merged = pd.concat([df,q[df.columns]],ignore_index=True)
        merged.to_csv(OUT/(dest+'.csv'),index=False,mode='x')
    test = pd.read_csv(OUT/'test.csv')
    summary = test.groupby('method').agg(f1=('macro_f1','mean'),sd=('macro_f1','std'),
        rare=('rare_attack_macro_recall','mean'),attack=('attack_recall','mean'),far=('normal_far','mean'))
    summary.to_csv(OUT/'test_summary.csv')
    print(summary)
    pivot = test.pivot(index='seed',columns='method',values='macro_f1')
    print('paired',pivot['quantile']-pivot.gain)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
