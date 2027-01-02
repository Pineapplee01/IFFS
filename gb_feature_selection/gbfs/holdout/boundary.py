"""Training-only local and inter-ball selection with persistent leaf membership."""
import time
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.tree import DecisionTreeClassifier
from gbfs.balls import BallTree, bic_improvement
from .ranking import OPTIONS
from .forward import candidate, halves, CATS
from .partitions import centers, repair

MODES=('Full','LocalInc','NoRare','NoEdge','Shuffle','NoRadius','Rebuild','Tree','TreeLocal')
def describe(x,g,y):
    n=np.bincount(g)
    mu=centers(x,g,n)
    radius=np.bincount(g,weights=np.linalg.norm(x-mu[g],axis=1))/n
    c=int(y.max())+1
    counts=np.bincount(g*c+y,minlength=len(n)*c).reshape(len(n),c)
    return counts,mu,radius

def graph(h,mu,r,seed,mode):
    """Single nearest heterogeneous neighbour per ball. Hold labels fixed in rewiring."""
    label=h.argmax(1)
    n=h.sum(1)
    total=h.sum(0)
    c=len(total)
    edges=[]
    if len(np.unique(label))>1:
        d=cdist(mu,mu)
        span=r[:,None]+r
        margin=d-span if mode!='NoRadius' else d
        margin[label[:,None]==label]=np.inf
        src=np.arange(len(h))
        dst=margin.argmin(1)
        gap=margin[src,dst]
        # Priority for touching balls. Same source weights in the rewired control.
        weight=np.sqrt(n/len(label))*(h[src,label]/n)/(1+np.maximum(0,gap))
        if mode=='Shuffle':
            rng=np.random.default_rng(seed)
            orig=dst.copy()
            for lab in np.unique(label[dst]):
                at=np.flatnonzero(label[orig]==lab)
                dst[at]=rng.permutation(orig[at])
            assert np.array_equal(label[orig],label[dst])
        edges=[(int(i),int(label[i]),int(j),int(label[j]),float(w)) for i,j,w in zip(src,dst,weight)]
    # Rare class regions that would disappear under a majority-only ball label.
    rare=[int(total.argmin())] if c==2 else (1+np.argsort(total[1:],kind='stable')[:3]).tolist()
    boundary=[]
    for a in rare:
        for i in np.flatnonzero(h[:,a]>=4):
            row=h[i].copy()
            row[a]=0
            b=int(row.argmax())
            if row[b]<4:continue
            w=np.sqrt(h[i,a]/total[a])*row[b]/n[i]
            boundary.append((int(i),a,int(i),b,float(w)))
    return edges,boundary

def index_edges(edges):
    if not edges:return None
    i,a,j,b,w=map(np.array,zip(*edges))
    return i,a,j,b,w/w.sum()

def contrast(hist,edge):
    if edge is None:return 0.
    i,a,j,b,w=edge
    # Distribution differences must agree across independent group halves.
    p=hist.transpose(0,3,2,1)
    u,v=p[i,a],p[j,b]
    nu,nv=u.sum(2),v.sum(2)
    reliability=np.minimum(nu,nv).min(1)
    delta=np.sqrt(u/nu.clip(1)[:,:,None])-np.sqrt(v/nv.clip(1)[:,:,None])
    agreement=.5*np.einsum('ij,ij->i',delta[:,0],delta[:,1]).clip(0,2)
    return float(w@(agreement*reliability/(reliability+8)))

def incremental(x,g,y,h):
    """Never move samples across previous leaves. Test at most one Lloyd split per mixed leaf."""
    tree=BallTree(**dict(OPTIONS,purity_mode='bic'))
    order=np.argsort(g,kind='stable')
    sizes=h.sum(1)
    ends=sizes.cumsum()
    out=g.copy()
    count=len(h)
    trials=0
    for i in np.flatnonzero((sizes>=64)&((h>0).sum(1)>1)):
        ix=order[ends[i]-sizes[i]:ends[i]]
        if np.ptp(x[ix,-1])==0:continue
        trials+=1
        points=x[ix]
        a,b=tree._centres(points)
        side=tree.partition(points,a,b).astype(bool)
        if min(side.sum(),len(ix)-side.sum())<32:continue
        if bic_improvement(y[ix],side)>0:
            out[ix[side]]=count
            count+=1
    return out,trials

def capacity_tree(x,y,target,seed):
    if target==1:return np.zeros(len(y),dtype=int),0
    tree=DecisionTreeClassifier(max_leaf_nodes=target,min_samples_leaf=32,criterion='entropy',random_state=seed)
    g,_,_=repair(x,tree.fit(x,y).apply(x),target)
    sizes=np.bincount(g).tolist()
    breaks=0
    rng=np.random.default_rng(seed)
    while len(sizes)<target:
        i=int(np.argmax(sizes))
        ix=np.flatnonzero(g==i)
        assert len(ix)>=64
        j=x[ix].var(0).argmax()
        ranks=np.lexsort((rng.random(len(ix)),x[ix,j]))
        right=ix[ranks[len(ix)//2:]]
        g[right]=len(sizes)
        sizes[i]-=len(right);sizes.append(len(right))
        breaks+=1
    return g,breaks

def select(q,y,names,groups,seed,mode,targets=None,k=12):
    assert mode in MODES
    clock=time.perf_counter
    st=clock()
    n=len(y)
    count=np.bincount(y);c=len(count)
    weight=.5/n+.5/(c*count)
    code=halves(groups,71000+seed)*c+y
    g=np.zeros(n,dtype=np.int64)
    h=count[None,:]
    mu=np.empty((1,0));r=np.zeros(1)
    cols=[];steps=[]
    update=0.
    bins=q.max(1).astype(int)+1
    for t in range(k):
        seed_t=seed+7103*(t+1)
        edges,rare=graph(h,mu,r,seed_t,mode) if t else ([],[])
        if mode in ('LocalInc','TreeLocal','NoEdge'):edges=[]
        if mode in ('LocalInc','TreeLocal','NoRare'):rare=[]
        ei,ri=index_edges(edges),index_edges(rare)
        scores={}
        offsets={}
        live=np.flatnonzero((h.sum(1)>=64)&((h>0).sum(1)>1))
        for j,col in enumerate(q):
            if j in cols:continue
            b=int(bins[j])
            if b not in offsets:offsets[b]=g*(2*c*b)+code
            hist=np.bincount(offsets[b]+np.multiply(col,2*c,dtype=np.int32),
                        minlength=len(h)*b*2*c).reshape(len(h),b,2,c)
            local=0.
            if len(live):
                _,info,_=candidate(hist[live],names[j] in CATS,False,True)
                local=float(info.sum(0)@weight)
            scores[j]=[local,contrast(hist,ei),contrast(hist,ri)]
        # Keep score on the local scale. Fixed coefficients, no test tuning.
        peak=max(v[0] for v in scores.values())
        if peak<=1e-12:break
        for v in scores.values():v.append(v[0]+peak*(.35*v[1]+.20*v[2]))
        best=max(v[-1] for v in scores.values())
        j=next(j for j,v in scores.items() if v[-1]>=best-1e-12)
        cols.append(j)
        begin=clock()
        x=np.ascontiguousarray(q[cols].T,dtype=float)
        x/=np.maximum(1,x.max(0))
        trials=ties=0
        parents=len(h)
        if mode in ('Tree','TreeLocal'):
            g,ties=capacity_tree(x,y,targets[t],seed_t)
        elif t==0 or mode=='Rebuild':
            g=BallTree(**dict(OPTIONS,purity_mode='bic')).fit(x,y).predict(x)
        else:
            g,trials=incremental(x,g,y,h)
        h,mu,r=describe(x,g,y)
        assert h.sum(1).min()>=32 and h.sum()==n
        update+=clock()-begin
        steps.append(dict(field=names[j],parents=parents,balls=len(h),min_size=int(h.sum(1).min()),
            radius=float(r@h.sum(1)/n),purity=float(h.max(1).sum()/n),trials=trials,tie_splits=ties,
            edges=edges,rare=rare,seconds=clock()-st,update=update,
            scores={names[i]:v for i,v in scores.items()},peak=peak))
    return dict(cols=cols,steps=steps)
