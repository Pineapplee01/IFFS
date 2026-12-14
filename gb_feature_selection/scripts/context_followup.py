"""Controlled fixed-prefix probes. Training recovery, no industrial test data."""
from pathlib import Path
import numpy as np
import pandas as pd
from gbfs.balls import BallTree
from gbfs.information import global_bins, conditional_entropy

BASE = dict(n=1024, dims=6, noise=12, copies=0, strength=1., majority=.6)
CASES = {'base':{}, 'small':dict(n=256), 'large':dict(n=4096),
         'only_anchors':dict(dims=2), 'more_context':dict(dims=10),
         'more_candidates':dict(noise=48), 'duplicates':dict(copies=12),
         'weak':dict(strength=.25), 'null':dict(strength=0.),
         'imbalanced':dict(majority=.9), 'balanced_mix':dict(majority=.2)}


def probe(seed,case):
    p = {**BASE,**CASES[case]}
    rng = np.random.default_rng(seed)
    n = p['n']
    a,b,c = rng.integers(0,2,(3,n))
    u = rng.random(n)
    parity = np.where(rng.random(n)<p['strength'],a^b^c,rng.integers(0,2,n))
    y = np.where(u<p['majority'],0,np.where(u<(1+p['majority'])/2,1+2*a+b,5+parity))
    # Two clean separated anchor axes, additional continuous nuisance fields.
    X = np.column_stack([a,b,rng.uniform(-.2,.2,(n,p['dims']-2))]).astype(float)
    features = np.column_stack([c,rng.integers(0,2,(n,p['noise'])),np.tile(a[:,None],(1,p['copies']))])
    perm = rng.permutation(features.shape[1])
    joint = np.unique(global_bins(X),axis=0,return_inverse=True)[1].ravel()
    for mode in ['joint','gain','gini','geometry']:
        group = joint if mode=='joint' else BallTree(min_leaf=32,purity_limit=.93,
                 purity_mode='gain' if mode=='geometry' else mode).fit(
                 X,None if mode=='geometry' else y).predict(X)
        base = conditional_entropy(y,group,7)
        values = np.array([base-conditional_entropy(y,2*group+x,7) for x in features.T])
        # Raw local CMI only. Randomize ties; report when an anchor copy wins.
        winner = perm[np.argmax(values[perm])]
        yield dict(case=case,seed=seed,method=mode,groups=len(np.unique(group)),
                   hits=int(winner==0),copy_hit=int(winner>p['noise']),bits=values[0],
                   max_noise=values[1:p['noise']+1].max(),**p)


if __name__=='__main__':
    table = pd.DataFrame([r for case in CASES for seed in range(20) for r in probe(seed,case)])
    table.to_csv(Path('verified/followup/context.csv'),mode='x',index=False)
    print(table.pivot_table(index='case',columns='method',values='hits',aggfunc='sum'))
