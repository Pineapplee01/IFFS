"""Training-only E1/E3 paths. Common BIC ball rebuild, two independent trial heads."""
from time import perf_counter
import numpy as np
from scipy.stats import rankdata
from .hierarchy import CATS, candidate, halves

MODES = ('Raw','Range','Fixed','Std','Rank','D','A','Range-noCW','Range-noRC','Range-neither')

def scale(v, mode, fixed):
    if mode in ('Raw','D','A'):
        return v
    if mode=='Rank':
        v=rankdata(v,axis=0,method='average')
    span=fixed if mode=='Fixed' else v.std(0) if mode=='Std' else np.ptp(v,axis=0)
    return np.divide(v-v.min(0),span,out=np.zeros_like(v),where=span>1e-12)

def path(q,y,names,groups,seed,k,rebuild,mode):
    assert mode in MODES
    count=np.bincount(y)
    n,c=len(y),len(count)
    assert count.min()>0 and c>2
    totals=(np.array([count[0],n-count[0]]),count[1:])
    weights=[np.full(len(a),1/a.sum()) if mode in ('Range-noCW','Range-neither')
             else .5/a.sum()+.5/(len(a)*a) for a in totals]
    check=mode not in ('Range-noRC','Range-neither')
    code=halves(groups,71000+seed)*c+y
    bins=q.max(1).astype(int)+1
    g=np.zeros(n,dtype=np.int64)
    selected,steps=[],[]
    clock=perf_counter()
    for step in range(k):
        m=int(g.max()+1)
        cols=[j for j in range(len(q)) if j not in selected]
        components=[]
        for j in cols:
            b=int(bins[j])
            index=(g*b+q[j])*(2*c)+code
            hist=np.bincount(index,minlength=m*b*2*c).reshape(m,b,2,c)
            attack=hist[:,:,:,1:]
            binary=np.stack([hist[:,:,:,0],attack.sum(3)],axis=3)
            comp=[]
            for h,w in zip((binary,attack),weights):
                _,info,_=candidate(h,names[j] in CATS,False,check)
                comp.append(info.sum(0)*w)
            components.append(comp)
        v=np.array([[z.sum() for z in pair] for pair in components])
        if not step:fixed=np.ptp(v,axis=0)
        u=scale(v,mode,fixed)
        coeff=np.array([1.,0.] if mode=='D' else [0.,1.] if mode=='A' else [.5,.5])
        score=u@coeff
        if (v@coeff).max()<=2e-12:break
        win=int(np.flatnonzero(score>=score.max()-1e-12)[0])
        j=cols[win]
        selected.append(j)
        before=perf_counter()
        g=rebuild(q[selected],y).astype(np.int64)
        after=perf_counter()
        sizes=np.bincount(g)
        assert sizes.min()>=32
        table=np.bincount(g*c+y,minlength=len(sizes)*c).reshape(-1,c)
        steps.append(dict(field=names[j],parents=m,balls=len(sizes),min_size=int(sizes.min()),
             median_size=float(np.median(sizes)),purity=float(table.max(1).sum()/n),
             seconds=after-clock,rebuild=after-before,components=[z.tolist() for z in components[win]],
             scores={names[x]:[*v[i],*u[i],score[i]] for i,x in enumerate(cols)}))
    return selected,steps
