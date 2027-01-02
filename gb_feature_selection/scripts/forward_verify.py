"""Replay the chosen cuts without using the forward algorithm or candidate histograms."""
import numpy as np
import sys,json
from pathlib import Path
from gbfs.holdout.reliable_run import get_data,SEEDS,CATS
from gbfs.holdout.forward import VARIANTS

def cost(g,y):
    c=y.max()+1
    a=np.bincount(g*c+y,minlength=(g.max()+1)*c).reshape(-1,c)
    return (a*np.log2(a.sum(1,keepdims=True)/a.clip(1))).sum(0)

def check(root,ds,s):
    tr,_,_,y,_,q,names,_=get_data(ds,s,'multiclass')
    y=y[tr]
    for v in VARIANTS:
        r=json.loads((root/f'{ds}_{s}_{v}.json').read_text())
        assert names==r['names'] and len(set(r['cols']))==12
        g=np.zeros(len(y),dtype=np.int64)
        h=cost(g,y)
        for t,(j,a) in enumerate(zip(r['cols'],r['steps'])):
            assert names[j]==a['field'] and len(a['scores'])==len(q)-t
            assert set(a['scores'])==set(names)-{names[i] for i in r['cols'][:t]}
            assert np.isclose(a['score'],max(a['scores'].values()))
            b=int(q[j].max())+1
            route=np.broadcast_to(np.arange(a['parents'])[:,None],(a['parents'],b)).copy()
            for level,parent,src,dst,cut in a['rules']:
                bins=np.arange(b)
                side=bins==cut if names[j] in CATS else bins<=cut
                route[parent,side&(route[parent]==src)]=dst
            g=route[g,q[j]]
            assert np.bincount(g).min()==a['min_size']>=32 and g.max()+1==a['balls']
            h2=cost(g,y)
            gain=(h-h2)/len(y)
            if v in ('Full','NoBIC','Class'):
                gain=.5*gain+.5*(h-h2)/(len(h)*np.bincount(y))
            actual=np.array(a['class_bits'])
            assert np.allclose(np.sum([l[1] for l in a['local']],0),actual)
            assert np.isclose(actual.sum(),a['score']) and np.all(actual>=0)
            if v in ('Raw','Class'):assert np.allclose(gain,actual,atol=1e-8)
            else:assert np.all(actual<=gain+1e-8) and np.all(actual>=gain*.5-1e-8)
            h=h2
    print(ds,s,'60 rounds verified',flush=True)

if __name__=='__main__':
    for ds in ('Edge','X'):
        for s in SEEDS:check(Path(sys.argv[1]),ds,s)
