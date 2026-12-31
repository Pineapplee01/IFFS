"""Purity-guided partition and matched region-count controls."""
from heapq import heappush, heappop

import numpy as np
from sklearn.cluster import KMeans
from sklearn.tree import DecisionTreeClassifier


def balls(x,y,purity=.95,min_leaf=30,depth=8,holdout=None):
    """Deterministic two-means splits in the current feature space.
    PCA-free initial centres near the two extremes of the most variable axis.
    """
    ids = np.zeros(len(y),dtype=int)
    targets = np.zeros(0 if holdout is None else len(holdout),dtype=int)
    stack = [(np.arange(len(y)),0,np.arange(len(targets)))]
    n = 0
    while stack:
        rows,level,test = stack.pop()
        if level<depth and len(rows)>=2*min_leaf and np.bincount(y[rows]).max()<purity*len(rows):
            a = x[rows]
            axis = a[:,a.var(0).argmax()]
            if np.ptp(axis)>0:
                # Two-means Lloyd iterations. Shared scale is fitted on train.
                c,d = a[axis.argmin()],a[axis.argmax()]
                last = None
                for _ in range(40):
                    mask = a @ (d-c) <= .5*(d@d-c@c)
                    if mask.all() or not mask.any() or np.array_equal(mask,last):
                        break
                    last = mask
                    c,d = a[mask].mean(0),a[~mask].mean(0)
                if min(mask.sum(),len(mask)-mask.sum()) >= min_leaf:
                    route = holdout[test] @ (d-c) <= .5*(d@d-c@c) if len(test) else np.empty(0,bool)
                    stack.extend([(rows[mask],level+1,test[route]),(rows[~mask],level+1,test[~route])])
                    continue
        ids[rows]=n
        targets[test]=n
        n+=1
    return ids if holdout is None else (ids,targets)


def blind(x,n,v=None):
    # Same geometric splits as balls; allocate the K leaves by size.
    stack=[];seq=0;leaves=[]
    def push(rows,test,level):
        nonlocal seq
        heappush(stack,(-len(rows),seq,rows,test,level));seq+=1
    push(np.arange(len(x)),np.arange(0 if v is None else len(v)),0)
    while len(stack)+len(leaves)<n:
        assert stack
        neg,_,rows,test,level=heappop(stack)
        if level<8 and len(rows)>=60:
            a=x[rows];axis=a[:,a.var(0).argmax()]
            if np.ptp(axis)>0:
                c,d=a[axis.argmin()],a[axis.argmax()]
                last=None
                for _ in range(40):
                    mask=a@(d-c)<=.5*(d@d-c@c)
                    if mask.all() or not mask.any() or np.array_equal(mask,last):break
                    last=mask
                    c,d=a[mask].mean(0),a[~mask].mean(0)
                if min(mask.sum(),len(mask)-mask.sum())>=30:
                    route=v[test]@(d-c)<=.5*(d@d-c@c) if len(test) else np.empty(0,bool)
                    push(rows[mask],test[route],level+1);push(rows[~mask],test[~route],level+1)
                    continue
        leaves.append((rows,test))
    leaves.extend((item[2],item[3]) for item in stack)
    b=np.empty(len(x),int);h=np.empty(0 if v is None else len(v),int)
    for i,(rows,test) in enumerate(leaves):b[rows]=i;h[test]=i
    return b,h

def group(m,x,y,b,seed,v=None):
    n=b.max()+1
    if m=='Shuffle':
        rng=np.random.default_rng(seed)
        return rng.permutation(b),None if v is None else rng.choice(b,len(v))
    if n==1:return b,None if v is None else np.zeros(len(v),int)
    if m=='Blind':return blind(x,n,v)
    if m in ['KM','KM5']:
        model=KMeans(n_clusters=int(n),n_init=1 if m=='KM' else 5,random_state=42).fit(x)
        return model.labels_.astype(int),None if v is None else model.predict(v)
    assert m=='Tree'
    model=DecisionTreeClassifier(max_leaf_nodes=int(n),min_samples_leaf=30,random_state=42).fit(x,y)
    leaves,idx=np.unique(model.apply(x),return_inverse=True)
    return idx,None if v is None else np.searchsorted(leaves,model.apply(v))
