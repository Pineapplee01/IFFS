"""Training-only, post hoc. Entropy limits on a change confined to current terminal leaves."""
import argparse
from pathlib import Path
import numpy as np
from scripts.g1_generation import read,sha,save,c,make_trees
from scripts.g1_balls import ProposalTree
from scripts.p2_leaves import bits_by_leaf
from scripts.c1_audit import combine
from scripts.p1_support import ids


def bound(g,exact,y,t,b,L):
    # Weighted local upper bounds on B_new(t)-B_new(b), all computed on the same sample.
    def H(gr,labels=y):
        return bits_by_leaf(g,gr,labels,L)
    base=H(g)
    with_t=H(combine(g,t))
    with_b=H(combine(g,b))
    full=H(combine(exact,t))
    diff=with_b-with_t
    cap1=with_b-full
    cap2=H(combine(g,b),t.astype(np.int64))
    assert np.all(np.minimum(cap1,cap2)>=diff-1e-9)
    return diff,cap1,cap2


def run(root):
    result=[]
    dest=root/'training_limits.json'
    assert not dest.exists()
    cfg=read(root/'config.json')
    src=Path(cfg['source'])
    frozen=read(root/'frozen.json')
    for item,h in frozen.items():
        if not item.startswith('Edge/') or not item.endswith('/1'):
            continue
        d=root/item
        assert sha(d/'choices.json')==h
        r=read(d/'choices.json')
        names=r['names']
        k='8'
        f=r['cases'][k]
        prefix=[names.index(v) for v in f['prefix']]
        tr,_,_,_,_=c.resolve(src,'Edge',item.split('/')[1],1)
        y=np.load(src/'Edge/y.npy',mmap_mode='r')[tr]
        assert sha(c.P1/item/'q.npy')==r['q_sha256']
        q=np.load(c.P1/item/'q.npy',mmap_mode='r')
        _,_,g,z,_,_,info=make_trees(q,prefix,y)
        assert info==f['traces']['full']
        j=ids(q,prefix)
        candidates=f['candidates']
        scores=f['full']['G1']['fit']
        leader=f['methods']['G1']['field']
        assert leader not in ('icmp.checksum','udp.stream')
        # All G1 terminal statuses are checked against the independent terminal replay locally.
        for name in ['icmp.checksum','udp.stream']:
            if name not in candidates:
                continue
            t,b=q[names.index(name)],q[names.index(leader)]
            d0,c0,c1=bound(g,j,y,t,b,info['old'])
            diff,cap1,cap2=bound(z,j,y,t,b,info['new'])
            add=np.bincount(np.array(info['parent']),weights=diff,minlength=len(d0))
            assert (add<=np.minimum(c0,c1)+1e-9).all()
            assert abs(float(diff.sum())-scores[candidates.index(name)]+max(scores))<1e-8
            for leaf in range(len(diff)):
                result.append(dict(ds='Edge',k=8,p=1,seed=r['seed'],fold=r['fold'],leaf=leaf,
                            leader=leader,field=name,gap=float(diff[leaf]),cap_y=float(cap1[leaf]),
                            cap_q=float(cap2[leaf]),cap=float(min(cap1[leaf],cap2[leaf]))))
    save(dest,dict(rows=result,script=sha(Path(__file__)),frozen=sha(root/'frozen.json')))
    print('Training-only bounds checked:',len(result),sha(dest))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    a=ap.parse_args()
    if not __debug__:
        ap.error('assertions required')
    run(a.root)

