"""Training-only partition substitution. Class statistics and candidate() are fixed."""
from time import perf_counter
import numpy as np
from scipy.spatial.distance import cdist
from scipy.spatial import cKDTree
from sklearn.tree import DecisionTreeClassifier
from .forward import halves,candidate,CATS
from scripts.paired_task import rebuild

METHODS=('GB','Active','Global','Random','KMeans','CART','Local','LocalMatch')

def centers(x,g,n):
    return np.stack([np.bincount(g,weights=v,minlength=len(n))/n for v in x.T],axis=1)

def geometry(x,g,y):
    c=int(y.max())+1
    n=np.bincount(g)
    a=centers(x,g,n)
    h=np.bincount(g*c+y,minlength=len(n)*c).reshape(-1,c)
    label=h.argmax(1)
    r=np.bincount(g,weights=np.linalg.norm(x-a[g],axis=1))/n
    same=label[:,None]==label[None,:]
    dist=cdist(a,a)
    dist[same]=np.inf
    gap=dist-r[:,None]-r
    margin=gap.min(1)
    valid=np.isfinite(margin)
    w=n/n.sum()
    return dict(radius=float(w@r),purity=float(h.max(1).sum()/n.sum()),
        covered_classes=int(len(np.unique(label))),pure_mass=float(w[h.max(1)==n].sum()),
        overlap=float(w@(margin<0)) if valid.all() else None,
        margin=float(w@margin) if valid.all() else None,
        separation=float(w@dist.min(1)) if valid.all() else None,
        counts=h.tolist(),radii=r.tolist(),centers=a.tolist())

def repair(x,g,target):
    """Merge smallest with nearest center and re-split by feasible high-variance cuts."""
    g=np.unique(g,return_inverse=True)[1].ravel()
    n=np.bincount(g)
    a=centers(x,g,n)
    ids=np.arange(len(n))
    merges=0
    while (n>0).sum()>target or n[n>0].min()<32:
        i=np.where(n>0,n,np.inf).argmin()
        d=((a-a[i])**2).sum(1)
        d[n==0]=np.inf
        d[i]=np.inf
        j=d.argmin()
        a[j]=(a[j]*n[j]+a[i]*n[i])/(n[i]+n[j])
        n[j]+=n[i];n[i]=0
        ids[ids==i]=j
        merges+=1
    g=np.searchsorted(np.flatnonzero(n),ids[g])
    n=n[n>0].tolist()
    blocked=set()
    splits=0
    while len(n)<target:
        eligible=[i for i,v in enumerate(n) if v>=64 and i not in blocked]
        if not eligible:break
        i=max(eligible,key=lambda i:n[i])
        ix=np.flatnonzero(g==i)
        u=x[ix]
        for j in np.argsort(-u.var(0),kind='stable'):
            vals,nums=np.unique(u[:,j],return_counts=True)
            left=nums.cumsum()
            ok=(left>=32)&(len(ix)-left>=32)
            if not ok.any():continue
            cut=vals[np.where(ok,np.abs(left-len(ix)/2),np.inf).argmin()]
            right=ix[u[:,j]>cut]
            g[right]=len(n)
            n[i]-=len(right);n.append(len(right))
            splits+=1
            break
        else:blocked.add(i)
    return g,merges,splits

def flat(x,target,rng):
    # Compress identical training vectors exactly. Weighted Lloyd, no row sampling.
    key=x.view(np.dtype((np.void,x.dtype.itemsize*x.shape[1]))).ravel()
    _,idx,inv,w=np.unique(key,return_index=True,return_inverse=True,return_counts=True)
    z=x[idx]
    a=z[rng.choice(len(z),min(target,len(z)),replace=False)]
    for _ in range(15):
        g=cKDTree(a).query(z,workers=1)[1]
        n=np.bincount(g,minlength=len(a))
        if not n.all():g=np.unique(g,return_inverse=True)[1].ravel()
        new=np.stack([np.bincount(g,weights=u*w)/np.bincount(g,weights=w) for u in z.T],axis=1)
        if len(a)==len(new) and np.allclose(new,a):break
        a=new
    return g[inv.ravel()]

def choose(q,y,names,code,selected,g,active):
    n=len(y)
    count=np.bincount(y)
    c=len(count)
    w=.5/n+.5/(c*count)
    m=int(g.max()+1)
    rows=slice(None)
    if active:
        hist=np.bincount(g*c+y,minlength=m*c).reshape(m,c)
        live=(hist.sum(1)>=64)&((hist>0).sum(1)>1)
        if not live.any():return None
        if not live.all():
            rows=np.flatnonzero(live[g])
            g=live.cumsum()[g[rows]]-1
            code=code[rows]
            m=int(live.sum())
    best=0.;win=None;scores={}
    for j,col in enumerate(q):
        if j in selected:continue
        x=col[rows]
        b=int(col.max())+1
        hist=np.bincount((g*b+x)*(2*c)+code,minlength=m*b*2*c).reshape(m,b,2,c)
        route,info,_=candidate(hist,names[j] in CATS,False,True)
        score=float(info.sum(0)@w)
        scores[names[j]]=score
        if score>best+1e-12:
            best=score
            win=(j,route)
    if win is None:return None
    return *win,scores,len(g),m

def run(q,y,names,groups,seed,mode,prior,ref,strict=False):
    st=perf_counter()
    code=halves(groups,71000+seed)*(int(y.max())+1)+y
    g=np.zeros(len(y),dtype=np.int64)
    selected=[];steps=[]
    overhead=0.;partition=0.
    for t in range(12):
        expected=prior['steps'][t]
        target=expected['balls']
        result=choose(q,y,names,code,selected,g,mode=='Active')
        if result is None:break
        j,route,scores,scanned,live=result
        if mode in ('GB','Active'):
            assert j==prior['cols'][t] and max(abs(v-expected['scores'][f]) for f,v in scores.items())<1e-9
        selected.append(j)
        start=perf_counter()
        rng=np.random.default_rng(seed+7013*(t+1))
        merges=splits=ties=0
        if mode in ('GB','Active'):g=rebuild(q[selected],y).astype(np.int64)
        elif mode=='Global' or (target==1 and mode!='Local'):g=np.zeros(len(y),dtype=np.int64)
        elif mode=='Random':
            sizes=ref['steps'][t]['sizes']
            g=rng.permutation(np.repeat(np.arange(len(sizes)),sizes))
        else:
            x=np.ascontiguousarray(q[selected].T,dtype=float)
            x/=np.maximum(x.max(0),1)
            if mode=='KMeans':g=flat(x,target,rng)
            elif mode=='CART':
                tree=DecisionTreeClassifier(criterion='entropy',min_samples_leaf=32,max_leaf_nodes=target,random_state=seed)
                g=tree.fit(x,y).apply(x)
            elif mode in ('Local','LocalMatch'):g=route[g,q[j]]
            else:raise ValueError(mode)
            if mode!='Local':g,merges,splits=repair(x,g,target)
            if strict and mode!='Local':
                # Capacity fallback only when every remaining coordinate cut violates support.
                # Break equal feature vectors independently of row labels and source order.
                size=np.bincount(g).tolist()
                while len(size)<target:
                    i=int(np.argmax(size))
                    ix=np.flatnonzero(g==i)
                    assert len(ix)>=64
                    axis=int(x[ix].var(0).argmax())
                    order=np.lexsort((rng.random(len(ix)),x[ix,axis]))
                    right=ix[order[len(ix)//2:]]
                    g[right]=len(size)
                    size[i]-=len(right)
                    size.append(len(right))
                    ties+=1
        partition+=perf_counter()-start
        n=np.bincount(g)
        assert n.min()>=32
        if mode in ('GB','Active'):assert len(n)==target
        now=perf_counter()
        x=np.ascontiguousarray(q[selected].T,dtype=float)
        x/=np.maximum(x.max(0),1)
        diag=geometry(x,g,y)
        steps.append(dict(field=names[j],scores=scores,scanned=scanned,live=live,
            sizes=n.tolist(),target=target,balls=len(n),merges=merges,splits=splits,tie_splits=ties,
            seconds=now-st-overhead,partition=partition,**diag))
        overhead+=perf_counter()-now
    return dict(cols=selected,steps=steps,diagnostic_s=overhead)
