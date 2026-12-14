"""Fold-local SFS-GBC ablation on real benchmark data. No test-fold parameter search."""
from pathlib import Path
import argparse
import hashlib
import zipfile
import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, f1_score
from scripts.gb_baseline_compare import load_module, REFS, sfsgbc_select
from scripts.granularity_study import joint_rank
from gbfs.information import filter_ranking
from gbfs.selector import LocalSelector

DATA = REFS.parent/'utils'/'GBRS'/'GBRS'/'DataSet'
OUT = Path('verified/reference_diagnosis')
SHAPES = {'wine':(178,14),'sonar':(208,61),'wdbc':(569,31),'Glass':(214,10)}


def read(name):
    f = DATA/(name+'.csv')
    if name == 'Glass':
        f = Path('data/reference_uci/Glass.zip')
        with zipfile.ZipFile(f) as archive:
            raw = archive.read('glass.data')
        from io import BytesIO
        data = pd.read_csv(BytesIO(raw),header=None).to_numpy(float)
        assert data.shape==(214,11)
        return data[:,1:-1],np.unique(data[:,-1],return_inverse=True)[1],hashlib.sha256(raw).hexdigest()
    data = pd.read_csv(f,header=None).to_numpy(float)
    assert data.shape == SHAPES[name] and np.isfinite(data).all()
    return data[:,1:], np.unique(data[:,0],return_inverse=True)[1], hashlib.sha256(f.read_bytes()).hexdigest()


def fold(name,i,tr,te,sigma):
    X,y,digest = read(name)
    seed = 173+i
    np.random.seed(seed)
    scale = MinMaxScaler().fit(X[tr])
    A,B = scale.transform(X[tr]),scale.transform(X[te])
    yt = y[tr]
    module = load_module('sfs',REFS/'SFS-GBC'/'MAIN')
    full,rank = sfsgbc_select(module,X[tr],yt,sigma,.96)
    k = len(full)
    assert k and len(set(full))==k and len(set(rank))==X.shape[1]
    methods = dict(full=full, gc_matched=rank[:k], all=list(range(X.shape[1])),
                   gc5=rank[:5], joint5=joint_rank(A,yt,5),
                   cmim5=filter_ranking(A,yt,5,'cmim'))
    for group in ['purity','geometry','equal_m']:
        sel = LocalSelector(5,group,True,seed,min_leaf=32,purity_limit=.93,max_depth=10,
                            max_iter=15,candidate_encoding='quantile').fit(A,yt,list(range(A.shape[1])))
        methods[group+'5'] = sel.selected_
    rows = []
    for method,idx in methods.items():
        cols = sorted(idx)
        for classifier,model in [('KNN',KNeighborsClassifier(5)),
                   ('CART',DecisionTreeClassifier(max_depth=10,random_state=seed)),('GNB',GaussianNB())]:
            pred = model.fit(A[:,cols],yt).predict(B[:,cols])
            rows.append(dict(dataset=name,fold=i,seed=seed,sigma=sigma,method=method,k=len(cols),
                        classifier=classifier,acc=accuracy_score(y[te],pred),
                        macro_f1=f1_score(y[te],pred,average='macro',zero_division=0),
                        fields='|'.join(map(str,cols)),source_sha256=digest))
    print(name,i,k,flush=True)
    return rows


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('datasets',nargs='+',choices=SHAPES)
    p.add_argument('--sigma',type=float,default=1.3)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--jobs',type=int,default=6)
    args = p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    for name in args.datasets:
        X,y,_ = read(name)
        folds = RepeatedStratifiedKFold(n_splits=10,n_repeats=args.repeats,random_state=173)
        with parallel_config(backend='loky',inner_max_num_threads=1):
            result = Parallel(n_jobs=args.jobs)(delayed(fold)(name,i,tr,te,args.sigma)
                        for i,(tr,te) in enumerate(folds.split(X,y)))
        df = pd.DataFrame([r for batch in result for r in batch])
        tag = 'Glass_UCI' if name=='Glass' else name
        df.to_csv(OUT/f'{tag}_{args.sigma}.csv',index=False,mode='x')
        print(df.groupby('method')[['acc','k']].mean(),flush=True)
