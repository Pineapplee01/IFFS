"""Protocol-controlled industrial evaluation. Validation locks are written before test predictions."""
import json,os,time,sys
from pathlib import Path
import numpy as np
from joblib import Parallel,delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.utils.class_weight import compute_sample_weight
from gbfs.reporting import assess
from scripts.safe_registry import SEEDS,OUT
from scripts.industrial_cv3 import BUDGETS

MODES=('MI','CMIM','V5','geometry')
def settings(ds,key):
    root=OUT/ds
    labels=json.loads((root/'registry.json').read_text())['labels']
    ranks=json.loads((root/(key+'_ranks.json')).read_text())
    y,split=[np.load(root/(p+'.npy'),mmap_mode='r') for p in ('y',key)]
    return root,labels,ranks,y,split


def classify(root,key,stage,cols,tr,te,y,labels,model,steps=0):
    from sklearn.metrics import log_loss
    seed=int(key.split('_')[0])
    z=np.load(root/f'{key}_{stage}.npy',mmap_mode='r')
    train=z[list(cols)].T.copy()
    a,b=train[tr],train[te]
    del train
    yt=y[tr]
    rare=1+np.argsort(np.bincount(yt)[1:],kind='stable')[:3]
    start=time.monotonic()
    if model=='RF':
        clf=RandomForestClassifier(n_estimators=64,class_weight='balanced',n_jobs=1,random_state=seed)
        clf.fit(a,yt)
    else:
        weights=compute_sample_weight('balanced',yt)
        if model=='XGB':
            from xgboost import XGBClassifier
            clf=XGBClassifier(n_estimators=32,max_depth=5,learning_rate=.15,n_jobs=1,
                              tree_method='hist',random_state=seed,verbosity=0)
            clf.fit(a,yt,sample_weight=weights)
        elif model=='MLP':
            clf=MLPClassifier(hidden_layer_sizes=(64,),batch_size=2048,alpha=.0001,
                              learning_rate_init=.003,random_state=seed)
            for _ in range(steps):
                clf.partial_fit(a,yt,classes=np.arange(len(labels)),sample_weight=weights)
        else: raise ValueError(model)
    fit=time.monotonic()-start
    prob=clf.predict_proba(b)
    pred=prob.argmax(1)
    elapsed=time.monotonic()-start-fit
    metrics,classes,cm=assess(y[te],pred,labels,rare)
    return dict(**metrics,balanced_accuracy=float(np.mean([r['recall'] for r in classes])),
                worst_recall=min(r['recall'] for r in classes),fit_seconds=fit,predict_seconds=elapsed,
                loss=float(log_loss(y[te],prob.astype(float)/prob.sum(1,dtype=float)[:,None])),
                recall=[r['recall'] for r in classes])


def shortlist(r,mode,k):
    return tuple(sorted(r['ranks'][mode]['order'][:k])) if mode!='all' else tuple(range(len(r['names'])))


def lock(ds,key):
    root,labels,ranks,y,split=settings(ds,key)
    dest=root/(key+'_lock.json')
    if dest.exists():return
    tr,va=[np.flatnonzero(split==i) for i in (0,1)]
    r=ranks['train']
    cache={};decisions={}
    for mode in MODES:
        cols=shortlist(r,mode,5)
        if cols not in cache:
            def fit(model,steps):
                return classify(root,key,'train',cols,tr,va,y,labels,model,steps)
            rf=fit('RF',0)
            mlp={e:fit('MLP',e)['loss'] for e in (4,8)}
            cache[cols]=dict(rf_validation=rf['macro_f1'],epochs=min(mlp,key=mlp.get),val_loss=mlp)
        decisions[mode]=cache[cols]
    decisions['winner']=max(['V5','geometry'],key=lambda m:decisions[m]['rf_validation'])
    dest.write_text(json.dumps(decisions,allow_nan=False))
    print('locked',ds,key,flush=True)


def test(ds,key,model):
    root,labels,ranks,y,split=settings(ds,key)
    cfg=json.loads((root/(key+'_lock.json')).read_text())
    stage='refit' if 'refit' in ranks else 'train'
    tr=np.flatnonzero(split!=2 if stage=='refit' else split==0)
    te=np.flatnonzero(split==2)
    r=ranks[stage]
    dest=root/f'{key}_{model}.json'
    if dest.exists():return
    rows=[];cache={}
    for mode in (*MODES,'all'):
        for k in (['all'] if mode=='all' else BUDGETS if model=='RF' else [5]):
            cols=shortlist(r,mode,k)
            steps=cfg[mode]['epochs'] if model=='MLP' and mode!='all' else (8 if model=='MLP' else 0)
            if (cols,steps) not in cache:
                cache[cols,steps]=classify(root,key,stage,cols,tr,te,y,labels,model,steps)
            rows.append(dict(ds=ds,key=key,model=model,mode=mode,k=k,
                             fields=[r['names'][j] for j in cols],epochs=steps,
                             **cache[cols,steps]))
    dest.write_text(json.dumps(rows,allow_nan=False))
    print('tested',ds,key,model,flush=True)


def main():
    jobs=[(d,f'{s}_{i}') for s in SEEDS for i in range(4) for d in ('X','Edge')]
    n=int(os.getenv('IFFS_JOBS','36'))
    if '--test' not in sys.argv:
        Parallel(n_jobs=min(24,n),batch_size=1)(delayed(lock)(*j) for j in jobs)
    if '--lock' in sys.argv:return
    assert all((OUT/d/(k+'_lock.json')).exists() for d,k in jobs)
    Parallel(n_jobs=n,batch_size=1)(delayed(test)(d,k,m) for d,k in jobs for m in ('RF','XGB','MLP'))


if __name__=='__main__':
    if not any(s in sys.argv for s in ('--test','--lock')):
        from scripts.safe_rank import run
        run()
    main()
