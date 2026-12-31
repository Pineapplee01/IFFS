"""Original fixed-budget filters. Positive region is a GBRS-inspired adaptation."""
import numpy as np
from sklearn.cluster import KMeans

from gbfs.balls import balls
from gbfs.information import mi, local_gains


def information_orders(z,y,k):
    # JMI uses sum I((X_j,X_s);Y) over previously selected X_s.
    d = z.shape[1]
    base = np.array([mi(col,y) for col in z.T])
    order = np.argsort(-base, kind='stable').tolist()
    orders = {'MI':order[:k]}
    for name in ('mRMR','JMI'):
        chosen = [order[0]]
        scores = np.zeros(d)
        while len(chosen)<k:
            prev = z[:,chosen[-1]]
            for f in range(d):
                if f in chosen:
                    scores[f] = -np.inf
                elif name == 'mRMR':
                    scores[f] += base[f]-mi(z[:,f],prev)
                else:
                    scores[f] += mi(z[:,f]*(prev.max()+1)+prev,y)
            chosen.append(int(np.argmax(scores)))
        orders[name] = chosen
    return orders,base


def positive(x,y):
    # GBRS-inspired fixed-budget positive region; no overlap refinement.
    b = balls(x,y,purity=1.)
    counts = np.bincount(b*(y.max()+1)+y,minlength=(b.max()+1)*(y.max()+1)).reshape(-1,y.max()+1)
    return counts[(counts>0).sum(1)==1].sum()

def positive_order(x,y,k,base):
    selected=[]
    details=[]
    for step in range(k):
        scores = {j:int(positive(x[:,selected+[j]],y)) for j in range(x.shape[1]) if j not in selected}
        j = max(scores,key=lambda f:(scores[f],base[f],-f))
        details.append((step+1,j,scores[j],sum(v==scores[j] for v in scores.values())))
        selected.append(j)
    return selected,details


def local_order(x,z,y,k,base,partition='ball'):
    selected=[]
    details=[]
    for step in range(k):
        b = balls(x[:,selected],y) if selected else np.zeros(len(y),int)
        num=int(b.max()+1)
        if partition=='kmeans' and num>1:
            b=KMeans(n_clusters=num,random_state=42,n_init=1).fit_predict(x[:,selected]).astype(int)
        gains=local_gains(b,z,y)
        j=max((f for f in range(x.shape[1]) if f not in selected),
              key=lambda f:(round(gains[f],12),base[f],-f))
        details.append((step+1,j,num,float(gains[j]),float(base[j])))
        selected.append(j)
    return selected,details


def field_scores(z,y,s,kind):
    v=z[:,s]
    if kind=='mRMR':return np.array([mi(v,w) for w in z.T])
    return np.array([mi(w*(v.max()+1)+v,y) for w in z.T])
def paired(pre,base,values,mode):
    if mode=='MI':return base
    if mode=='mRMR':return base-values.mean(0)
    if mode=='JMI':return values.mean(0)
    assert mode=='CMIM'
    return (values-base[list(pre),None]).min(0)


def cmim(z,y,base,k):
    chosen=[int(np.argmax(base))]
    scores=np.full(z.shape[1],np.inf)
    while len(chosen)<k:
        v=z[:,chosen[-1]]
        for j,f in enumerate(z.T):
            if j in chosen:scores[j]=-np.inf
            else:scores[j]=min(scores[j],mi(f*(v.max()+1)+v,y)-base[chosen[-1]])
        chosen.append(int(np.argmax(scores)))
    return chosen


def omega_positive(x,y):
    # Budget adapter for the majority-centre Omega split from GBNRS.
    total=0
    stack=[(np.arange(len(y)),0)]
    while stack:
        ix,depth=stack.pop()
        cnt=np.bincount(y[ix])
        if cnt.max()==len(ix):
            total+=len(ix)
            continue
        if depth>=8 or len(ix)<=30: continue
        remaining=ix
        while len(remaining):
            mode=np.bincount(y[remaining]).argmax()
            mask=y[remaining]==mode
            a=x[remaining]
            dist=np.linalg.norm(a-a[mask].mean(0),axis=1).round(6)
            take=dist<=np.round(dist[mask].mean(),6)
            if take.all() or not take.any():
                if len(remaining)<len(ix):stack.append((remaining,depth+1))
                break
            stack.append((remaining[take],depth+1))
            remaining=remaining[~take]
    return total

def omega_order(x,y,base):
    keep=list(range(x.shape[1]))
    removed=[]
    while len(keep)>1:
        j=max(keep,key=lambda i:(omega_positive(x[:,[a for a in keep if a!=i]],y),-base[i],i))
        keep.remove(j)
        removed.append(j)
    return keep+removed[::-1]
