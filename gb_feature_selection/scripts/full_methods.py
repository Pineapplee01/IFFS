"""Natural-cardinality, full-search baselines. No artificially truncated baseline outputs."""
import json,sys,time,os,gc,ctypes,subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from threadpoolctl import threadpool_limits
from scripts.replay_safe import load,folds,encode,PREV
from scripts.gb_matched import SFS,gc_scores,gbdh
from gbfs.balls import BallTree
from gbfs.reporting import assess

OUT=Path('verified/full_methods')
OUT.mkdir(exist_ok=True)
def split2(x):
    tree=BallTree(max_iter=30)
    a,b=tree._centres(x)
    return tree.partition(x,a,b)

class FullGeometry(SFS.GBFI):
    """Previously rejected leaves are invariant under deterministic binary splits."""
    def two_means_split(self,x):
        return split2(x)

    def GB_split(self,gb_index=0,gb_label=None):
        # Only the newly appended ball is unprocessed. Earlier stable balls cannot split.
        super().GB_split(len(self.GB_list)-1,gb_label)


def sfs(A,y):
    a=MinMaxScaler().fit_transform(A.astype(float))
    scores=gc_scores(a,y)
    best=int(scores.argmax())
    order=[best]+[int(i) for i in np.argsort(scores)[::-1] if i!=best]
    lab,cnt=np.unique(y,return_counts=True)
    ix=np.argsort(-cnt,kind='stable')
    keep=[]; history=[]; prev=None
    for j in order:
        cols=keep+[j]
        table=pd.DataFrame(a[:,cols])
        table['label']=y
        gb=FullGeometry(table,[1]*a.shape[1],cols,lab[ix],cnt[ix])
        val=float(gb.run())
        ok=prev is None or val>.96*prev
        history.append(dict(field=j,gc=float(scores[j]),icc=float(gb.ICC),icd=float(gb.ICD),before=prev,
                            value=val,accepted=ok,balls=len(gb.GB_list)))
        if ok:keep=cols;prev=val
        if len(history)%10==0:print('SFS',len(y),len(history),len(keep),flush=True)
        del gb,table
    assert len(history)==A.shape[1] and len(keep)==sum(r['accepted'] for r in history)
    return keep,history


def evaluate(z,cols,tr,te,y,seed):
    chosen=z[sorted(cols)].T
    clf=RandomForestClassifier(n_estimators=64,class_weight='balanced',random_state=seed,n_jobs=4)
    yt=y[tr]
    pred=clf.fit(chosen[tr],yt).predict(chosen[te])
    rare=1+np.argsort(np.bincount(yt)[1:],kind='stable')[:3]
    metrics,rows,_=assess(y[te],pred,list(range(int(y.max()+1))),rare)
    return dict(**metrics,recall=[r['recall'] for r in rows])


def save(file,obj):
    temp=file.with_suffix('.tmp')
    temp.write_text(json.dumps(obj,allow_nan=False,default=lambda v:v.item()))
    temp.replace(file)


def run(ds,seed,requested,methods):
    x,names,y,g=load(ds)
    for fold,(tr,te,sha) in enumerate(folds(ds,y,g,seed),1):
        if str(fold) not in requested:continue
        prefix=f'{ds}_{seed}_{fold}_'
        z,q,fields,_=encode(x,tr,names)
        yt=y[tr]
        for m in methods:
            file=OUT/(prefix+m+'.json')
            if file.exists():
                assert json.loads(file.read_text())['sha']==sha
                continue
            np.random.seed(seed)
            data=z[:,tr].T.copy()
            print('start',prefix,m,data.shape,flush=True)
            t=time.perf_counter()
            if m=='SFS':cols,steps=sfs(data,yt)
            elif m=='GBDH':cols,steps=gbdh(data,yt)
            elif m=='GBNRS':
                from scripts.full_nrs import reduce_nrs
                cols,steps=reduce_nrs(data,yt)
            else:raise ValueError(m)
            elapsed=time.perf_counter()-t
            del data
            assert cols and len(cols)==len(set(cols))
            result=dict(ds=ds,seed=seed,fold=fold,sha=sha,method=m,k=len(cols),names=fields,
                        selected=[fields[j] for j in cols],trace=steps,seconds=elapsed,
                        train=len(tr),test=len(te),**evaluate(z,cols,tr,te,y,seed))
            save(file,result)
            print(prefix,m,len(cols),elapsed,result['macro_f1'],flush=True)
            gc.collect()
        del z,q
if __name__=='__main__':
    with threadpool_limits(limits=1):
        for ds in sys.argv[1].split(','):run(ds,int(sys.argv[2]),sys.argv[3],sys.argv[4:])
