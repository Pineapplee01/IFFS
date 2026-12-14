"""Mechanism test. Known anchors, invariant majority, variable minority context."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from gbfs.balls import Grouping
from gbfs.information import scores
from gbfs.selector import LocalSelector


def make(seed, context, n=4096):
    rng = np.random.default_rng(seed)
    a,b,c = rng.integers(0,2,(3,n))
    u = rng.random(n)
    # 60% majority in every region. Labels 1..4 expose the anchor pair.
    # Labels 5 and 6 encode a three-way interaction. With context=0,
    # no label distribution signal is available to guide anchor splitting.
    y = np.where(u < .60, 0, np.where(u < .60+context, 1+2*a+b, 5+(a^b^c)))
    X = np.column_stack([a,b,c,a,rng.integers(0,2,(n,10))]).astype(float)
    return X,y


def run(out):
    rows = []
    out.mkdir(exist_ok=False, parents=True)
    for context in (0., .05, .25):
        for seed in range(20):
            X,y = make(seed,context)
            for kind,mode in [('purity','gain'), ('purity','bic'), ('geometry','gain'),
                              ('equal_m','bic')]:
                options = dict(min_leaf=32, purity_limit=.93, purity_mode=mode)
                grp = Grouping(kind,options,seed).fit(X[:,:2],y)
                g = grp.predict(X[:,:2])
                vals,_,_ = scores(X,y,g,[0,1])
                best = max(vals,key=lambda v:v[2])[0]
                sel = LocalSelector(3,kind,True,seed,**options).fit(X,y,list(range(X.shape[1])))
                rows.append(dict(context=context,seed=seed,kind=kind,mode=mode,
                                 groups=len(np.unique(g)),fixed=int(best==2),
                                 greedy=int(2 in sel.selected_),c_score=vals[0][2],
                                 copy_score=vals[1][2]))
    df = pd.DataFrame(rows)
    df.to_csv(out/'probe.csv', index=False)
    summary = df.groupby(['context','kind','mode']).agg(
        groups=('groups','mean'), fixed_hits=('fixed','sum'), greedy_hits=('greedy','sum'),
        mean_bits=('c_score','mean'), max_copy=('copy_score','max'))
    summary.to_csv(out/'summary.csv')
    print(summary)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    with threadpool_limits(limits=1):
        run(p.parse_args().out)
