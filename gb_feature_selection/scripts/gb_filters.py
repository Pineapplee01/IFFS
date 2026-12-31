"""Discrete filter controls on the exact codes of the frozen experiment."""
import numpy as np

def entropy(x):
    counts=np.bincount(x)
    v=counts[counts>0]/len(x)
    return -v@np.log2(v)

def filter5(q,y,mode):
    q=q.astype(np.int32)
    target=y.astype(np.int32)
    size=int(target.max()+1)
    hy=entropy(target)
    hx=np.array([entropy(a) for a in q])
    mi=hx+hy-np.array([entropy(a*size+target) for a in q])
    chosen=[int(np.argmax(mi))]
    sums=np.zeros(len(q))
    for step in range(1,5):
        j=chosen[-1]
        radix=int(q[j].max()+1)
        for i in range(len(q)):
            if i in chosen:continue
            pair=q[i]*radix+q[j]
            joint=entropy(pair)
            if mode=='mRMR':
                sums[i]+=mi[i]-(hx[j]+hx[i]-joint)
            elif mode=='JMI':
                sums[i]+=joint+hy-entropy(pair*size+target)
            else:raise ValueError(mode)
        sums[chosen]=-np.inf
        chosen.append(int(np.argmax(sums)))
    return chosen,{}
