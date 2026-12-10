"""Fixed-anchor mechanism check and end-to-end greedy retrieval are distinct tests."""
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
from .balls import Grouping
from .information import scores, filter_ranking, conditional_entropy
from .selector import LocalSelector


def make(seed,n):
    rng=np.random.default_rng(seed)
    a,b,c,r=rng.integers(0,2,size=(4,n))
    # r is unobserved: if r=0 use OR(a,b), if r=1 use three-bit XOR.
    y=np.where(r==0,a|b,2+(a^b^c))
    x=np.stack([a,b,c,a,1+3*b,*(rng.integers(0,2,n) for _ in range(10))],axis=1).astype(float)
    names=['a','b','interaction_c','copy_a','affine_b']+[f'noise_{j}' for j in range(10)]
    return x,y,names


def run(out,seeds=10,samples=4096,purity_mode='gain'):
    if seeds<1 or samples<50:raise ValueError('positive seed count and >=50 samples required')
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if (out/'mechanism.csv').exists():raise ValueError('mechanism output already exists')
    rows=[]
    for seed in range(seeds):
        x,y,names=make(seed,samples)
        # Oracle partition of the two selected binary anchors. Direct CMI here
        # is the check for the scoring mechanism, independent of tree granularity.
        groups=(2*x[:,0]+x[:,1]).astype(int)
        vals,_,_=scores(x,y,groups,[0,1])
        ranks=LocalSelector(3,'purity',True,seed,min_leaf=30,purity_limit=.99,
                            purity_mode=purity_mode).fit(x,y,names).selected_
        cmi=filter_ranking(x,y,3,'cmim')
        rows.append(dict(seed=seed,n=samples,purity_mode=purity_mode,
                         oracle_c_score=dict((j,s) for j,_,s in vals)[2],
                         oracle_dup_score=dict((j,s) for j,_,s in vals)[3],
                         gb_retrieved_c=int(2 in ranks),cmim_retrieved_c=int(2 in cmi),
                         gb_selected=','.join(names[i] for i in ranks),cmim_selected=','.join(names[i] for i in cmi)))
    pd.DataFrame(rows).to_csv(out/'mechanism.csv',index=False)
    hit=int(pd.DataFrame(rows).gb_retrieved_c.sum())
    print(f"Mechanism counts: {out/'mechanism.csv'} (exact population oracle I(Y;c|a,b)=0.5 bit); "
          f"gb_retrieved_c={hit}/{seeds}, rule={purity_mode}")
