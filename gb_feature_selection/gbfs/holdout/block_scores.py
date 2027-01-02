"""Same candidate scores. Reuse per-radix offsets, prune non-splittable histogram blocks."""
from gbfs.holdout.forward import candidate,CATS
import numpy as np
def block_scores(q,y,names,code,selected,g,active):
    count=np.bincount(y)
    c=len(count)
    weights=.5/len(y)+.5/(c*count)
    m=int(g.max()+1)
    if active:
        a=np.bincount(g*c+y,minlength=m*c).reshape(m,c)
        live=np.flatnonzero((a.sum(1)>=64)&((a>0).sum(1)>1))
    else:live=np.arange(m)
    offsets={}
    scores={}
    for j,x in enumerate(q):
        if j in selected:continue
        b=int(x.max())+1
        if b not in offsets:offsets[b]=g*(b*2*c)+code
        ix=offsets[b]+np.multiply(x,2*c,dtype=np.int32)
        h=np.bincount(ix,minlength=m*b*2*c).reshape(m,b,2,c)
        if len(live)<m:h=h[live]
        _,info,_=candidate(h,names[j] in CATS,False,True)
        scores[names[j]]=float(info.sum(0)@weights)
    return max(scores,key=scores.get),scores,len(live)
