"""Training-only fixed-budget selectors, with ties resolved in source order."""
import ctypes
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.ensemble import RandomForestClassifier
from gbfs.holdout.reliable_run import source, halves, BallTree, CheckedTree, rank, score, OPTIONS

def relief(A,y,s):
    rng=np.random.default_rng(s)
    ids=rng.choice(len(y),256,replace=False)
    prior=np.bincount(y)/len(y)
    weights=np.zeros(A.shape[1])
    for c,p in enumerate(prior):
        ix=np.where(y==c)[0]
        a=A[ix].astype(float)
        h=min(10,len(ix)-1)
        assert h>0
        for block in np.array_split(ids,16):
            dist=cdist(A[block],a,'cityblock')
            hit=y[block]==c
            dist[np.where(hit)[0],np.searchsorted(ix,block[hit])]=np.inf
            near=np.argpartition(dist,h-1,axis=1)[:,:h]
            delta=np.abs(A[block,None]-a[near]).mean(1)
            weights+=np.where(hit,-1,p/(1-prior[y[block]]))@delta
    return weights/len(ids)

def choose(method,A,y,q,ds,s,tr):
    m,_,num=method.partition('-')
    k=int(num or '5')
    assert 1<=k<=len(q)
    lib=ctypes.CDLL('./counts.so')
    lib.gains.restype=None
    if m in ('MI','CMIM'):
        return rank(q,y,m,k,lib)
    if m in ('P1','Stop'):
        if k==1:
            return rank(q,y,'MI',1,lib)
        ix=rank(q,y,'CMIM',k-1,lib)[0]
        a=np.ascontiguousarray(q[ix].T,dtype=float)
        a/=np.maximum(1,a.max(0))
        opts=dict(OPTIONS,purity_mode='bic')
        if m=='P1':
            tree=BallTree(**opts).fit(a,y)
        else:
            half=halves(np.load(source(ds)/'groups.npy')[tr].astype(np.int64),71000+s)
            tree=CheckedTree(**opts).fit_checked(a,y,half,'terminal')
        val=score(q,y,tree.predict(a),[None],ix,lib)
        return ix+[int(np.flatnonzero(val>=val.max()-1e-10)[0])],dict(balls=tree.n_leaves)
    if m in ('mRMR','JMI'):
        zero=np.zeros(len(y),dtype=np.int64)
        mi=score(q,y,zero,[None],[],lib)
        order=[]
        accum=np.zeros_like(mi)
        for j in range(k):
            if j==0:
                val=mi.copy()
            else:
                last=q[order[-1]]
                gain=score(q,last,zero,[None],order,lib) if m=='mRMR' else score(q,y,last,[None],order,lib)
                gain[order]=0.
                accum+=gain
                val=mi-accum/j if m=='mRMR' else accum.copy()
            val[order]=-np.inf
            order.append(int(np.flatnonzero(val>=val.max()-1e-10)[0]))
        return order,{}
    if m=='ReliefF':
        val=relief(A,y,s)
    elif m=='Fisher':
        mu=A.mean(0,dtype=float)
        between=np.zeros(len(q))
        within=np.zeros(len(q))
        for c in np.unique(y):
            b=A[y==c].astype(float)
            between+=len(b)*(b.mean(0)-mu)**2
            within+=len(b)*b.var(0)
        val=between/np.maximum(within,1e-20)
    elif m=='RF':
        val=RandomForestClassifier(n_estimators=64,random_state=s,n_jobs=1,class_weight='balanced').fit(A,y).feature_importances_
    else:
        raise ValueError(method)
    return np.argsort(-val,kind='stable')[:k].tolist(),val.tolist()
