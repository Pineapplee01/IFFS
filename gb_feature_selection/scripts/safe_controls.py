"""Supplementary 70/10/20 controls. Author-style MI with three neighbors; X65 metadata ablation."""
import json,os
import numpy as np
import pandas as pd
from joblib import Parallel,delayed
from sklearn.feature_selection import mutual_info_classif
from scripts.safe_eval import classify,settings
from scripts.safe_registry import OUT,SEEDS,ROOT,CATS
from scripts.safe_rank import encode
from gbfs.information import conditional_entropy,global_bins

def estimate(ds,seed):
    key=f'{seed}_0'
    root,labels,ranks,y,split=settings(ds,key)
    r=ranks['train']
    z=np.load(root/f'{key}_train.npy',mmap_mode='r')
    tr=np.flatnonzero(split==0)
    out=root/f'{key}_knn.npy'
    if out.exists():return
    scores=mutual_info_classif(z[:,tr].T.copy().astype(float),y[tr],n_neighbors=3,
             discrete_features=np.array([name in CATS for name in r['names']]),random_state=seed,n_jobs=1)
    np.save(out,scores)
    print('knn',ds,key,flush=True)


def control(ds,seed):
    key=f'{seed}_0'
    root,labels,ranks,y,split=settings(ds,key)
    tr,va,te=[np.flatnonzero(split==v) for v in range(3)]
    r=ranks['train']
    names=r['names']
    order=np.argsort(-np.load(root/f'{key}_knn.npy'),kind='stable')
    grid=sorted(set([5,10,20,30,min(len(names),50),len(names)]))
    def fit(k,held):
        return classify(root,key,'train',sorted(order[:k]),tr,held,y,labels,'RF')
    val={k:fit(k,va)['macro_f1'] for k in grid}
    k=max(grid,key=lambda a:val[a])
    lock=dict(k=k,validation=val,ranking=[names[j] for j in order])
    (root/f'{key}_knn_lock.json').write_text(json.dumps(lock))
    five=fit(5,te)
    rows=[dict(ds=ds,seed=seed,method='MI_3NN',budget=5,fields='|'.join(names[j] for j in order[:5]),**five),
          dict(ds=ds,seed=seed,method='MI_3NN_valid',budget=k,fields='|'.join(names[j] for j in order[:k]),
               **(five if k==5 else fit(k,te)))]
    if ds=='X':
        meta=['Date','Scr_IP','Des_IP','Timestamp']
        df=pd.read_csv(ROOT/'X-IIoTID dataset.csv',usecols=meta,dtype=str,keep_default_na=False)
        a=[]
        for col in meta:
            s=df[col].str.strip().replace({'':None,'?':None,'-':None})
            if col=='Timestamp':v=pd.to_numeric(s,errors='coerce').to_numpy(float)
            else:
                v=pd.factorize(s,sort=True)[0].astype(float)
                v[v<0]=np.nan
            a.append(v)
        # Reuse the same compact ordinal encoding for the three metadata categories.
        zm,qm,_,_=encode(np.stack(a),tr,['Service']*3+['Timestamp'])
        raw=np.load(root/'data.npy',mmap_mode='r')
        allnames=json.loads((root/'registry.json').read_text())['names']
        z,q,base,_=encode(raw,tr,allnames)
        assert base==names
        both=names+meta
        code=np.vstack([q,qm])
        best=np.argsort([conditional_entropy(y[tr],c,len(labels)) for c in code],kind='stable')[:5]
        np.save(root/f'{key}_meta',np.vstack([z,zm]))
        result=classify(root,key,'meta',sorted(best),tr,te,y,labels,'RF')
        rows.append(dict(ds=ds,seed=seed,method='X65_MI',budget=5,fields='|'.join(both[j] for j in best),**result))
    (root/f'{key}_controls.json').write_text(json.dumps(rows,allow_nan=False))
    print('controls',ds,key,flush=True)
    return rows

if __name__=='__main__':
    jobs=[(ds,s) for s in SEEDS for ds in ['X','Edge']]
    Parallel(n_jobs=10)(delayed(estimate)(*j) for j in jobs)
    rows=Parallel(n_jobs=10)(delayed(control)(*j) for j in jobs)
    pd.DataFrame([r for group in rows for r in group]).to_csv(OUT/'controls.csv',index=False)
