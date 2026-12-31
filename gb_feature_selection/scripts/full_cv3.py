"""Full-data CV on Linux. Cache identical classifiers within one frozen run only."""
import fcntl
import os
import json
import sys
import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from sklearn.ensemble import RandomForestClassifier
from gbfs.reporting import assess
from scripts.full_data import OUT, SOURCES
from scripts.industrial_cv3 import trial, BUDGETS

BASE = ['V5','V6','V7','V7_corrected','CMIM','joint','MI','all','V0','V1','V2','V3','V4']
CONTROL = ['geometry','equal_m','random','absolute','bic','gini','no_control']
FIXED = ['fixed_V5','fixed_geometry','fixed_equal_m','fixed_random']
METHODS = [BASE+CONTROL+FIXED, ['V5','V6','V7','V7_corrected']+CONTROL+FIXED]


def task(ds,fold,robust,method):
    root = OUT/ds
    tag = ('R_' if robust else '')+method
    dest = root/f'fold{fold}'/(tag+'.json')
    if dest.exists():
        return
    meta = json.loads((root/'card.json').read_text())
    x,y,g,idx = [np.load(root/(k+'.npy'),mmap_mode='r') for k in ('x','y','g','fold')]
    tr,te = np.flatnonzero(idx!=fold),np.flatnonzero(idx==fold)
    def evaluate(key,A,B,yt,test,labels,rare,seed):
        cache = dest.parent/('rf_'+'_'.join(map(str,key))+'.json')
        with cache.with_suffix('.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if not cache.exists():
                rf = RandomForestClassifier(n_estimators=64,class_weight='balanced',random_state=seed,n_jobs=1)
                pred = rf.fit(A[:,key],yt).predict(B[:,key])
                scores,classes,_ = assess(test,pred,labels,rare)
                tmp = cache.with_suffix('.tmp')
                tmp.write_text(json.dumps([scores,classes,None],allow_nan=False))
                tmp.replace(cache)
            return json.loads(cache.read_text())
    results = trial(ds,x,y,g,meta['fields'],meta['labels'],fold,tr,te,robust,
                    methods=[method],budgets=BUDGETS,evaluator=evaluate)
    assert results[0] and results[3][0]['overlap']==0
    tmp = dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(results,default=lambda v:v.item(),allow_nan=False))
    tmp.replace(dest)
    print('finished',ds,fold,tag,flush=True)


def collect():
    out = OUT/'report'
    out.mkdir(exist_ok=True)
    tables = [[],[],[],[]]
    for ds in SOURCES:
        root = OUT/ds
        (out/(ds+'.json')).write_bytes((root/'card.json').read_bytes())
        np.save(out/(ds+'_fold.npy'),np.load(root/'fold.npy'))
        for i in range(1,4):
            for robust,methods in enumerate(METHODS):
                for m in methods:
                    src = root/f'fold{i}'/(('R_' if robust else '')+m+'.json')
                    for j,rows in enumerate(json.loads(src.read_text())):
                        for row in rows:
                            if j!=3 or (not robust and m=='V5'):
                                tables[j].append(dict(scale='robust' if robust else 'minmax',**row))
    for rows,filename in zip(tables,['scores','classes','trace','audit']):
        pd.DataFrame(rows).to_csv(out/(filename+'.csv'),index=False)
    s = pd.DataFrame(tables[0])
    assert not s.duplicated(['dataset','fold','scale','method','k']).any()
    assert s.groupby(['dataset','scale','method','k']).size().eq(3).all()
    summary = s.groupby(['dataset','scale','method','k']).agg(f1=('macro_f1','mean'),
          sd=('macro_f1','std'),rare=('rare_attack_macro_recall','mean'),
          far=('normal_far','mean'),attack=('attack_recall','mean'))
    summary.to_csv(out/'summary.csv')
    print('COMPLETE',len(s),flush=True)


if __name__=='__main__':
    if '--collect' not in sys.argv:
        jobs = []
        for ds in SOURCES:
            for i in range(1,4):
                (OUT/ds/f'fold{i}').mkdir(exist_ok=True)
        for mode,methods in enumerate(METHODS):
            for m in methods:
                for ds in ['X','Edge']:
                    for i in range(1,4):
                        jobs.append(delayed(task)(ds,i,mode,m))
        with parallel_config(backend='loky',inner_max_num_threads=1):
            Parallel(n_jobs=int(os.environ.get('IFFS_JOBS','20')),batch_size=1)(jobs)
    collect()
