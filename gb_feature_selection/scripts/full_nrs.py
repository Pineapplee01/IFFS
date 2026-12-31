"""Full static GBNRS backward search for full-size tables.
Same pure-ball filter, deletion test, rebuild and stopping semantics as CFS/GBNRS.py.
Scale adaptation: finite leaf resolution, deterministic bisection and capped Lloyd refinement.
"""
import statistics
import numpy as np
from sklearn.cluster import KMeans

def bisect(X):
    # Lloyd with two farthest-point seeds; constant cells stay intact.
    norms=np.einsum('ij,ij->i',X,X)
    a=X[np.argmax(norms-2*(X@X.mean(0)))]
    b=X[np.argmax(norms-2*(X@a))]
    prev=None
    for _ in range(30):
        right=(X@(b-a))>.5*(b@b-a@a)
        n=right.sum()
        if n==0 or n==len(X):return None
        if prev is not None and np.array_equal(prev,right):break
        sm=right.astype(X.dtype)@X
        a=(X.sum(0)-sm)/float(len(X)-n)
        b=sm/float(n)
        prev=right
    return right


def partition(X,y,minimum,retain):
    stack=[np.arange(len(y))]
    leaves=[]
    while stack:
        idx=stack.pop()
        if len(idx)<retain:continue
        target=y[idx]
        if len(idx)>minimum and target.max()!=target.min():
            right=bisect(X[idx])
            if right is not None:
                stack.extend((idx[right],idx[~right]))
                continue
        leaves.append(idx)
    if not leaves:return [],0
    init=np.asarray([X[ix].mean(0) for ix in leaves])
    rows=np.concatenate(leaves)
    cm=KMeans(n_clusters=len(init),init=init,n_init=1,max_iter=10,random_state=42)
    assignment=cm.fit_predict(X[rows])
    idx=rows[np.argsort(assignment,kind='stable')]
    cells=np.split(idx,np.cumsum(np.bincount(assignment))[:-1])
    pure=[cell for cell in cells if len(cell) and np.ptp(y[cell])==0]
    return pure,len(leaves)


def rebuild(X,y,retain):
    # The original filter accepts a nonempty pure set even for just one label.
    for scale in (64,128,256,512):
        minimum=int(np.ceil(len(y)/scale))
        pure,count=partition(X,y,minimum,retain)
        if pure:
            return pure,dict(minimum=minimum,initial=count,pure=len(pure),support=sum(map(len,pure)),
                             labels=len({y[p[0]] for p in pure}))
    return [],dict(reason='no pure balls')


def deletion(X,y,pure,j):
    keep=np.arange(X.shape[1])!=j
    rows=np.concatenate(pure)
    inputs=X[rows][:,keep]
    centers=np.asarray([X[i].mean(0)[keep] for i in pure])
    labels=KMeans(n_clusters=len(pure),init=centers,n_init=1,max_iter=1,random_state=42).fit_predict(inputs)
    c=int(y.max())+1
    hist=np.bincount(labels.astype(np.int64)*c+y[rows],minlength=len(pure)*c).reshape(-1,c)
    return statistics.mean(round(float(r.max()/r.sum()),3) for r in hist if r.sum())


def reduce_nrs(A,y):
    active=list(range(A.shape[1]))
    X=A
    pure,record=rebuild(X,y,2)
    if not pure:raise ValueError('empty initial pure partition')
    trace=[dict(initial=record)]
    for j in range(A.shape[1]):
        if len(active)==1:break
        pos=active.index(j)
        score=deletion(X,y,pure,pos)
        log=dict(field=j,mean_purity=score,remove=score>=.95)
        if log['remove']:
            trial=[k for k in active if k!=j]
            smaller=np.ascontiguousarray(A[:,trial])
            candidate,log['rebuild']=rebuild(smaller,y,3)
            if candidate:
                active,X,pure=trial,smaller,candidate
            else:
                log['remove']=False
                log['veto']='empty reconstruction'
        trace.append(log)
        if j%5==0:print('GBNRS',len(y),j,len(active),len(pure),flush=True)
    assert len(active)==1 or len(trace)==A.shape[1]+1
    return active,trace
