"""Aggregate held-out sample profiles of the single highest training contribution."""
import json
from pathlib import Path
import sys
import numpy as np
from .reliable_run import source,jobs
from .evaluation import write


def profile(root,ds,s,t):
    folder = root/f'{ds}_{s}_{t}'
    base = source(ds)
    data = np.load(base/'data.npy',mmap_mode='r')
    meta = json.loads((base/'registry.json').read_text())
    locked = json.loads((folder/'locked.json').read_text())
    with np.load(folder/'routes.npz') as z:
        te = z['row']
        y = np.load(base/'y.npy')[te]
        groups = np.load(base/'groups.npy')[te]
        for item in locked['plan']:
            if item['k']!=5 or item['method'] not in ('P1','Reliable'):
                continue
            w = np.array(item['weights'])
            top = int(w.argmax())
            inside = z[item['stage']]==top
            x = data[meta['names'].index(item['fields'][-1]),te]
            def stats(mask):
                v = x[mask]
                _,count = np.unique(groups[mask],return_counts=True)
                return dict(rows=len(v),groups=len(count),largest_group=int(count.max(initial=0)),
                       zero=int((v==0).sum()),missing=int(np.isnan(v).sum()),
                       distinct=len(np.unique(v)),classes={name:int((y[mask]==j).sum())
                        for j,name in enumerate(meta['labels'])})
            yield dict(ds=ds,task=t,seed=s,method=item['method'],field=item['fields'][-1],
                   top=top,train_share=float(w[top]/w.sum()) if w.sum()>0 else None,
                   inside=stats(inside),outside=stats(~inside))


if __name__=='__main__':
    write(Path(sys.argv[2]),[a for job in jobs() for a in profile(Path(sys.argv[1]),*job)])
