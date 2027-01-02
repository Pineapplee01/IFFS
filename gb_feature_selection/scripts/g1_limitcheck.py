"""Check G1 limits by counting empirical outcomes in dictionaries, not histogram kernels."""
import argparse
from collections import Counter,defaultdict
import math
from pathlib import Path
import numpy as np
from scripts.g1_generation import read,sha,save,c,OPTIONS,fingerprint,ProposalTree


def conditional(y,conditions):
    count=Counter(conditions)
    bins=Counter(zip(conditions,y))
    return math.fsum(n*math.log2(count[k]/n) for (k,_),n in bins.items())/len(y)


def run(root):
    file=root/'training_limits.json'
    data=read(file)
    cfg=read(root/'config.json')
    index=defaultdict(dict)
    for a in data['rows']:
        index[(a['seed'],a['fold'])][a['leaf'],a['field']]=a
    checks=[]
    for (seed,fold),limits in index.items():
        key=f'{seed}_{fold}'
        item=Path('Edge')/key/'1'
        names=read(root/item/'choices.json')['names']
        cs=read(root/item/'choices.json')['cases']['8']
        training=c.resolve(Path(cfg['source']),'Edge',key,1)[0]
        y=np.load(Path(cfg['source'])/'Edge'/'y.npy')[training]
        q=np.load(c.P1/item/'q.npy')
        p=q[[names.index(t) for t in cs['prefix']]].T.copy()
        x=p.astype(float)/np.maximum(p.max(axis=0),1)
        tree=ProposalTree(**OPTIONS).fit(x,y)
        g=tree.predict(x)
        assert fingerprint(g)==cs['traces']['full']['after']
        for leaf in range(tree.n_leaves):
            ix=np.flatnonzero(g==leaf)
            prefix=[tuple(row) for row in p[ix].tolist()]
            outcome=y[ix].tolist()
            b=q[names.index(cs['methods']['G1']['field']),ix].tolist()
            for name in ('icmp.checksum','udp.stream'):
                if name not in cs['candidates']:
                    continue
                t=q[names.index(name),ix].tolist()
                vals=limits.pop((leaf,name))
                hb=conditional(outcome,b)
                gap=hb-conditional(outcome,t)
                cy=hb-conditional(outcome,list(zip(prefix,t)))
                cq=conditional(t,b)
                checks.extend(abs(vals[k]-v*len(ix)/len(g)) for k,v in
                             [('gap',gap),('cap_y',cy),('cap_q',cq),('cap',min(cy,cq))])
        assert not limits
    assert len(index)==15 and len(checks)==4*len(data['rows']) and max(checks)<1e-11
    out=dict(script=sha(Path(__file__)),input=sha(file),values=len(checks),error=max(checks))
    assert not (root/'limit_check.json').exists()
    save(root/'limit_check.json',out)
    print(out)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    args=ap.parse_args()
    if not __debug__:
        ap.error('assertions required')
    run(args.root)

