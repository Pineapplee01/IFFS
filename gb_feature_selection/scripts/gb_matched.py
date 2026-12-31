"""Matched full-fold comparisons. Only aggregates and field names are written."""
import os,sys,time,hashlib,json,subprocess,gc
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.replay_safe import load,folds,PREV,encode
from scripts.gb_baseline_compare import REFS,load_module
from gbfs.reporting import assess
from sklearn.ensemble import RandomForestClassifier
from threadpoolctl import threadpool_limits
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
from scipy.spatial.distance import cdist
DEST=Path('verified/gb_matched')
SFS=load_module('sfs',REFS/'SFS-GBC'/'MAIN')


original_split=SFS.GBFI.two_means_split

def mass(x,radius):
    """Sum thresholded linear similarity in each row via sorted interval sums."""
    u,inv,n=np.unique(x,return_inverse=True,return_counts=True)
    left=np.searchsorted(u,u-radius-1e-14)
    right=np.searchsorted(u,u+radius+1e-14,side='right')
    t=1-radius
    for a,shift in [(left,0),(right,-1)]:
        ii=a+shift
        bad=(1-np.abs(u-u[ii]))<t
        a[bad]+=1 if shift==0 else -1
    size=np.r_[0,n.cumsum()]
    val=np.r_[0,(u*n).cumsum()]
    j=np.arange(len(u))
    return ((1-u)*(size[j]-size[left])+val[j]-val[left]+
            (1+u)*(size[right]-size[j])-val[right]+val[j])[inv.ravel()]


def gc_scores(A,y):
    counts=np.bincount(y)
    idx=[np.flatnonzero(y==c) for c in range(len(counts))]
    n=len(y)
    scores=[]
    for x in A.T:
        r=np.std(x)/1.3
        total=mass(x,r)
        same=np.empty(n)
        for rows in idx:same[rows]=mass(x[rows],r)
        scores.append(1-(total.sum()+counts@counts-2*same.sum())/n**2+
                      np.mean([np.mean(same[rows]/total[rows]) for rows in idx]))
    return np.array(scores)


def two_stage(A,y,ranking,limit):
    labels,counts=np.unique(y,return_counts=True)
    ix=np.argsort(-counts,kind='stable')
    picked=[];best=None;history=[]
    for j in ranking:
        cols=picked+[int(j)]
        df=pd.DataFrame(A[:,cols])
        df['label']=y
        model=SFS.GBFI(df,[1]*A.shape[1],cols,labels[ix],counts[ix])
        value=model.run()
        if len(y)>10000: print("stage2",len(y),int(j),round(value,5),len(picked),flush=True)
        accept=best is None or value>.96*best
        history.append([int(j),float(value),bool(accept)])
        if accept:
            best=value;picked=cols
        if len(picked)==limit:break
    return picked,history


def gbdh(A,y):
    archive=REFS/'GBDH-FS'/'GBDH-FS.rar'
    cell=''.join(json.loads(subprocess.check_output(['tar','-xOf',str(archive),'GBDH-FS/code/GBDH-FS.ipynb']))['cells'][0]['source'])
    assert hashlib.sha256(cell.encode()).hexdigest()=='dc03fd531e608a31aef7f8fe4e1fcdbe3cad591d7c05be48e77b24072769be45'
    ns={}
    exec(compile(cell.split('def train_and_evaluate')[0].replace('from matplotlib import pyplot as plt',''),'GBDH-FS.ipynb','exec'),ns)
    d=A.shape[1]
    data=np.column_stack([A,y,np.arange(len(A))])
    attrs=ns['global_attr_index']=ns['re_attr'](data[:,:-1])
    balls=ns['GBList'](data,list(range(d)),attrs)
    minimum=int(np.ceil(.05*len(y)))
    balls.init_granular_balls(purity=1,min_sample=minimum)
    labels=np.array([b.label for b in balls.granular_balls])
    diff=ns['Faia_vectorized'](balls.get_center(),attrs,.5)
    cut=ns['lamadax_fun'](diff,ns['Fai'](diff),labels)
    weights,_=ns['w_e'](diff,cut,labels,np.array(balls.get_data_size()))
    selected,_=ns['reduct2'](weights,d+1)
    return list(map(int,selected)),dict(min_sample=minimum,balls=len(labels),edges=len(weights))


def validate():
    rng=np.random.default_rng(9)
    for n in (60,151):
        a=rng.random((n,6))
        a[:,0]=rng.integers(2,size=n);a[:,1]=a[:,1].round(1)
        a=MinMaxScaler().fit_transform(a)
        y=rng.integers(0,3,size=n)
        ref=SFS.SFS_GBC(pd.DataFrame(np.c_[a,y]))
        np.random.seed(42)
        sub=ref.run(sigmas=[1.3],lanbda=.96)[0]
        vals=gc_scores(a,y)
        np.testing.assert_allclose(vals,ref.GC_list,atol=1e-10,rtol=0)
        np.random.seed(42)
        actual,_=two_stage(a,y,np.argsort(vals)[::-1],5)
        assert actual==sub[:5],(actual,sub)
    print('GC and two-stage checks passed',flush=True)


def one(ds,seed,fold,x,names,y,split,methods):
    tr,te,digest=split
    key=f'{ds}_{seed}_{fold}'
    z,q,kept,_=encode(x,tr,names)
    yt=y[tr]
    labels=['Normal']+[str(i) for i in range(1,y.max()+1)]
    rare=1+np.argsort(np.bincount(yt)[1:],kind='stable')[:3]
    def evaluate(method,cols,info,elapsed):
        assert len(set(cols))==len(cols) and cols
        clf=RandomForestClassifier(n_estimators=64,random_state=seed,class_weight='balanced',n_jobs=6)
        matrix=z[sorted(cols)].T
        pred=clf.fit(matrix[tr],yt).predict(matrix[te])
        metrics,_,_=assess(y[te],pred,labels,rare)
        result=dict(ds=ds,seed=seed,fold=fold,method=method,k=len(cols),train=len(tr),test=len(te),
                    fields=[kept[c] for c in cols],sha256=digest,selection_seconds=elapsed,details=info,**metrics)
        (DEST/f'{key}_{method}.json').write_text(json.dumps(result,allow_nan=False))
        print(key,method,len(cols),metrics['macro_f1'],info if method!='SFS5' else len(info),flush=True)
    for m in methods:
        if (DEST/f'{key}_{m}.json').exists():continue
        SFS.GBFI.two_means_split=original_split
        np.random.seed(seed)
        start=time.monotonic()
        print('start',key,m,flush=True)
        if m in ('mRMR','JMI'):
            from scripts.gb_filters import filter5
            cols,info=filter5(q,yt,m)
        elif m=='GBDH8':
            saved=json.loads((DEST/f'{key}_GBDH.json').read_text())
            assert saved['sha256']==digest and saved['k']>=8
            cols=[kept.index(c) for c in saved['fields'][:8]]
            info=saved['details']
        elif m=='GBDH':
            cols,info=gbdh(z[:,tr].T,yt)
        elif m in ('SFS5','SFSlite'):
            if m=='SFSlite':
                # Preserve full-data class-conditional splits but use one deterministic Lloyd start.
                from gbfs.balls import BallTree
                def split(self,X):
                    tree=BallTree(max_iter=30)
                    a,b=tree._centres(X)
                    return tree.partition(X,a,b)
                SFS.GBFI.two_means_split=split
            A=MinMaxScaler().fit_transform(z[:,tr].T.astype(float))
            rank=np.argsort(gc_scores(A,yt))[::-1]
            cols,info=two_stage(A,yt,rank,5)
            del A
        elif m=='GBNRSproj':
            from scripts.gb_projection import projection
            cols,info=projection(z[:,tr].T,yt)
        elif m=='recheck':
            scores=pd.read_csv(PREV/'scores.csv')
            row=scores[(scores.ds==ds)&(scores.seed==seed)&(scores.fold==fold)&(scores.model=='RF')&
                       (scores['mode']=='CMIM')&(scores.k=='5')].iloc[0]
            cols=[kept.index(c) for c in row.fields.split('|')]
            info={'expected':float(row.macro_f1)}
        else:raise ValueError(m)
        elapsed=saved['selection_seconds'] if m=='GBDH8' else time.monotonic()-start
        if cols:evaluate(m,cols,info,elapsed)
        if m=='GBDH' and len(cols)>5:evaluate('GBDH5',cols[:5],info,elapsed)
        gc.collect()


if __name__=='__main__':
    DEST.mkdir(exist_ok=True)
    with threadpool_limits(limits=1):
        validate()
        for ds in sys.argv[1].split(','):
            x,names,y,g=load(ds)
            for seed in map(int,sys.argv[2].split(',')):
                for i,split in enumerate(folds(ds,y,g,seed),1):
                    one(ds,seed,i,x,names,y,split,sys.argv[3:])
            del x
