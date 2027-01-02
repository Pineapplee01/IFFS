"""Direct mutual information cross-check independent of the conditional-count routine."""
import numpy as np
from sklearn.metrics import mutual_info_score
from scripts.compare_rank import choose

for seed in range(10):
    rng=np.random.default_rng(seed)
    q=rng.integers(0,7,(11,2001),dtype=np.uint8)
    y=rng.integers(0,5,q.shape[1],dtype=np.int64)
    for mode in ('JMI','mRMR'):
        got=choose(mode,None,y,q,None,None,None)[0]
        selected=[]
        for _ in range(5):
            def score(i):
                if not selected:return mutual_info_score(q[i],y)
                if mode=='JMI':
                    return sum(mutual_info_score(q[i]*7+q[j],y) for j in selected)
                return mutual_info_score(q[i],y)-np.mean([mutual_info_score(q[i],q[j]) for j in selected])
            selected.append(max([i for i in range(len(q)) if i not in selected],key=score))
        assert selected==got,(mode,got,selected)
print('20 independent top-five checks passed')
