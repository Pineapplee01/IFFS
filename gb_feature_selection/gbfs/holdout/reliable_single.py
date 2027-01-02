"""Supplementary top-only swaps when the rest of the test set is constant."""
from pathlib import Path
import sys
import numpy as np
import json
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from .cohort import SEEDS
from .reliable_run import get_data,reference
from .reliable_eval import macro
from .evaluation import write


def probe(root,evaluation,s):
    name = f'Edge_{s}_multiclass'
    tr,va,te,y,z,q,names,_ = get_data('Edge',s,'multiclass')
    ytest = y[te]
    src = root/name
    routes = np.load(src/'routes.npz')
    assert np.array_equal(routes['row'],te)
    for item in json.loads((src/'locked.json').read_text())['plan']:
        if item['k']!=5 or item['method'] not in ('Reliable','P1'):
            continue
        method = item['method']
        result = json.loads((evaluation/name/(method+'_5.json')).read_text())
        fields = item['cols']
        col = fields.index(item['j'])
        a = z[fields].T
        test = a[te]
        clf = RandomForestClassifier(n_estimators=64,random_state=s,max_depth=result['depth'],
                class_weight='balanced',n_jobs=1).fit(a[tr],y[tr])
        pred = clf.predict(test)
        cm = confusion_matrix(ytest,pred)
        assert cm.tolist()==result['cm']
        top = int(np.argmax(item['weights']))
        mask = routes[item['stage']]==top
        rows = np.flatnonzero(mask)
        if method=='Reliable':
            assert np.ptp(test[~mask,col])==0
        losses = []
        for rep in range(5):
            rng = np.random.default_rng(10*s+rep)
            ordered = rows[np.lexsort((rng.random(len(rows)),test[rows,col]))]
            size = min(len(rows)//2,len(rows)-np.unique(test[rows,col],return_counts=True)[1].max())
            assert size>=1000
            ix = rng.choice(size,1000,replace=False)
            pairs = np.stack([ordered[:size][ix],ordered[-size:][ix]],axis=1)
            ids = pairs.ravel()
            x = test[ids].copy()
            x[:,col] = test[pairs[:,::-1].ravel(),col]
            assert np.all(x[:,col]!=test[ids,col])
            alt = pred.copy()
            alt[ids] = clf.predict(x)
            losses.append(100*(macro(cm)-macro(confusion_matrix(ytest,alt))))
        yield dict(seed=s,method=method,field=item['fields'][-1],changed=2000,
                   loss=losses,mean=float(np.mean(losses)),top=top,support=len(rows))


if __name__=='__main__':
    output = []
    for s in SEEDS:
        output.extend(probe(Path(sys.argv[1]),Path(sys.argv[2]),s))
        print('top',s,flush=True)
    write(Path(sys.argv[3]),output)
