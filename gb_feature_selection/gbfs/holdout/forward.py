"""Greedy supervised granular-ball refinement. No ranking or external prefix input."""
import numpy as np
from .cohort import CATS
from .reliability import halves

VARIANTS=('Full','Raw','Class','Check','NoBIC')
def terms(a,b):
    # b is the child marginal. Each class gets n_c KL(child|c || child).
    n=a.sum(-2,keepdims=True)
    p=b/b.sum(-2,keepdims=True).clip(1)
    return (a*np.log2((a.clip(1)/n.clip(1))/p.clip(1e-30))).sum(-2)

def corrected(pair,raw):
    # [node,fold,side,class]. Test each conditional model on the opposite group half.
    n=pair.sum(2,keepdims=True)
    m=pair.sum(3,keepdims=True)
    base=(n+.5)/(n.sum(3,keepdims=True)+.5*pair.shape[-1])
    post=(pair+2*base)/(m+2)
    held=pair[:,::-1]
    rates=(held*np.log2(post/base)).sum(2)/held.sum(2).clip(1)
    repeat=rates.min(1).clip(0)*n.sum(1)[:,0,:]
    return .5*(raw+np.minimum(raw,repeat))

def split(hist,cat,bic,check):
    # histogram [parent,bin,fold,class]. For continuous fields test midpoint
    # Voronoi splits. For nominal fields split on a single one-hot coordinate.
    a=hist.sum(2)
    total=a.sum(1,keepdims=True)
    left=a if cat else a.cumsum(1)
    right=total-left
    sides=np.stack((left,right),axis=2)
    size=sides.sum(3,keepdims=True)
    gain=terms(sides,size).sum(2)
    valid=(size[...,0].min(2)>=32)&(a.sum(-1)>0)
    gain[~valid]=-np.inf
    j=gain.argmax(1)
    row=np.arange(len(j))
    best=gain[row,j]
    df=(total[:,0]>0).sum(1)-1
    penalty=.5*df*np.log2(total.sum((1,2)).clip(1))+np.log2(valid.sum(1).clip(1))
    accept=best>(penalty if bic else 1e-10)
    use=row[accept]
    if not len(use):return None
    mask=np.arange(hist.shape[1])[None,:]
    mask=mask==j[use,None] if cat else mask<=j[use,None]
    h=hist[use]
    l=(h*mask[:,:,None,None]).sum(1)
    pair=np.stack((l,h.sum(1)-l),axis=2)
    counts=pair.sum(1)
    raw=terms(counts,counts.sum(-1,keepdims=True)).clip(0)
    assert np.allclose(raw.sum(1),best[use],atol=1e-7)
    return use,mask,j[use],raw,corrected(pair,raw) if check else raw

def candidate(hist,cat,bic,check):
    # Refine each local ball by at most two successive binary partitions.
    m,b,_,c=hist.shape
    route=np.broadcast_to(np.arange(m)[:,None],(m,b)).copy()
    contribution=np.zeros((m,c))
    live=np.arange(m)
    source=live.copy()
    count=m
    rules=[]
    for level in range(2):
        answer=split(hist,cat,bic,check)
        if answer is None:break
        use,mask,j,raw,score=answer
        parent=live[use]
        ix=source[use]
        np.add.at(contribution,ix,score)
        new=np.arange(count,count+len(use))
        count+=len(use)
        for a,z,u,v in zip(parent,new,ix,j):
            rules.append([level,int(u),int(a),int(z),int(v)])
        cols=np.where((route[ix]==parent[:,None])&mask)
        route[ix[cols[0]],cols[1]]=new[cols[0]]
        if level==0:
            source=np.tile(ix,2)
            live=np.r_[new,parent]
            h=hist[use]
            left=h*mask[:,:,None,None]
            hist=np.concatenate([left,h-left])
    return route,contribution,rules

def forward(q,y,names,groups,seed,variant,k,timer,regroup=None,*,class_balance=None,reliability=None):
    assert variant in VARIANTS
    n=len(y)
    c=int(y.max()+1)
    totals=np.bincount(y)
    assert totals.min()>0
    weight=np.full(c,1/n)
    if class_balance is None:
        class_balance=variant in ('Full','Class','NoBIC')
    if class_balance:
        weight=.5*weight+.5/(c*totals)
    check=variant in ('Full','Check','NoBIC') if reliability is None else reliability
    half=halves(groups,71000+seed) if check else np.zeros(n,dtype=int)
    code=half*c+y
    bins=q.max(1).astype(int)+1
    g=np.zeros(n,dtype=np.int64)
    selected=[]
    steps=[]
    for step in range(k):
        m=int(g.max()+1)
        best=0.
        win=None
        scores={}
        for j,x in enumerate(q):
            if j in selected:continue
            b=int(bins[j])
            index=(g*b+x)*(2*c)+code
            hist=np.bincount(index,minlength=m*b*2*c).reshape(m,b,2,c)
            route,info,rules=candidate(hist,names[j] in CATS,variant!='NoBIC',check)
            value=float(info.sum(0)@weight)
            scores[names[j]]=value
            if value>best+1e-12:
                best=value
                win=(j,route,info,rules)
        if win is None:break
        j,route,info,rules=win
        selected.append(j)
        g=route[g,q[j]]
        support=np.bincount(g)
        assert support.min()>=32 and len(support)==m+len(rules)
        refined=len(support)
        if regroup is not None:
            g=regroup(q[selected],y).astype(np.int64)
            support=np.bincount(g)
            assert support.min()>=32
        trace=dict(field=names[j],score=best,parents=m,balls=len(support),min_size=int(support.min()),
                   class_bits=(info.sum(0)*weight).tolist(),local=[(int(i),(info[i]*weight).tolist())
                   for i in np.where(info.sum(1)>0)[0]],rules=rules,scores=scores,**timer())
        if regroup is not None:trace['proposed_balls']=refined
        steps.append(trace)
    return selected,steps
