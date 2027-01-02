"""Compare test assignments on exactly the same rows. No sample-level data exported."""
from itertools import combinations
import csv
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score
from .cohort import SEEDS

def overlap(root,ds,task):
    data = {}
    for s in SEEDS:
        src = root/f'{ds}_{s}_{task}'
        items = json.loads((src/'locked.json').read_text())['plan']
        with np.load(src/'routes.npz') as f:
            data[s] = ({a['method']:a for a in items if a['k']==5},dict(f))
    for i,j in combinations(SEEDS,2):
        a,x = data[i]
        b,y = data[j]
        rows,l,r = np.intersect1d(x['row'],y['row'],return_indices=True)
        assert len(rows)>1
        for method,u in a.items():
            v = b[method]
            g,h = x[u['stage']][l],y[v['stage']][r]
            p,q = np.array(u['weights'])[g],np.array(v['weights'])[h]
            rho = float(spearmanr(p,q).statistic) if np.ptp(p) and np.ptp(q) else None
            yield dict(dataset=ds,task=task,method=method,first=i,second=j,
                       shared=len(rows),ari=adjusted_rand_score(g,h),rho=rho,
                       same_field=u['fields'][-1]==v['fields'][-1],
                       jaccard=len(set(u['fields'])&set(v['fields']))/len(set(u['fields'])|set(v['fields'])))


if __name__=='__main__':
    root = Path(sys.argv[1])
    records = [r for ds in ('Edge','X') for task in ('binary','multiclass') for r in overlap(root,ds,task)]
    assert len(records)==200
    with Path(sys.argv[2]).open('x',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
