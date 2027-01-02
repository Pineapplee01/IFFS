"""Fixed two-head granular-ball selector. Split labels never enter scoring."""
import numpy as np
from .cohort import CATS
from .forward import candidate
from .reliability import halves

def hierarchy(q,y,names,groups,seed,k,rebuild):
    """Same current balls. Separate supervised trial cuts on all flows vs attacks only."""
    c=int(y.max()+1)
    n=len(y)
    cnt=np.bincount(y)
    assert cnt.min()>0 and c>2
    totals=(np.array([cnt[0],n-cnt[0]]),cnt[1:])
    weights=[.5/a.sum()+.5/(len(a)*a) for a in totals]
    code=halves(groups,71000+seed)*c+y
    bins=q.max(1).astype(int)+1
    g=np.zeros(n,dtype=np.int64)
    selected=[]
    steps=[]
    for step in range(k):
        m=int(g.max()+1)
        best=1e-12
        win=None
        scores={}
        for j,x in enumerate(q):
            if j in selected:continue
            b=int(bins[j])
            index=(g*b+x)*(2*c)+code
            hist=np.bincount(index,minlength=m*b*2*c).reshape(m,b,2,c)
            attack=hist[:,:,:,1:]
            binary=np.stack([hist[:,:,:,0],attack.sum(3)],axis=3)
            assert binary.sum()==n and attack.sum()==n-cnt[0]
            ds=[]
            for data,w in zip((binary,attack),weights):
                _,info,_=candidate(data,names[j] in CATS,False,True)
                ds.append(info.sum(0)*w)
            det,typ=[float(z.sum()) for z in ds]
            total=.5*det+.5*typ
            scores[names[j]]=[det,typ,total]
            if total>best+1e-12:
                best=total
                win=(j,ds)
        if win is None:break
        j,ds=win
        selected.append(j)
        g=rebuild(q[selected],y).astype(np.int64)
        assert np.bincount(g).min()>=32
        steps.append(dict(field=names[j],parents=m,balls=int(g.max()+1),
                      components=[z.tolist() for z in ds],scores=scores))
    return selected,steps
