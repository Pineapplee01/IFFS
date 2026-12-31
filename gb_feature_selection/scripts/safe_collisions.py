"""Secondary audit: transformed full-feature collisions, including imputation and float32 rounding."""
from joblib import Parallel,delayed
import numpy as np
import pandas as pd
from scripts.safe_registry import OUT, SEEDS

def probe(ds,s,f):
    src=OUT/ds
    key=f'{s}_{f}'
    idx=np.load(src/(key+'.npy'))
    result=[]
    for stage in (['train','refit'] if f else ['train']):
        z=np.load(src/f'{key}_{stage}.npy',mmap_mode='r')
        h=pd.util.hash_pandas_object(pd.DataFrame(z.T),index=False)
        train=idx!=2 if stage=='refit' else idx==0
        for held in ([1,2] if stage=='train' else [2]):
            mask=idx==held
            count=int(h[mask].isin(h[train]).sum())
            result.append(dict(dataset=ds,seed=s,fold=f,stage=stage,held=held,
                               size=int(mask.sum()),matches=count,rate=count/mask.sum()))
    return result

if __name__=='__main__':
    batches=Parallel(n_jobs=5)(delayed(probe)(ds,s,f) for ds in ['Edge','X'] for s in SEEDS for f in range(4))
    a=pd.DataFrame([v for rows in batches for v in rows])
    a.to_csv(OUT/'collisions.csv',index=False)
    print(a.groupby(['dataset','stage','held']).rate.agg(['min','mean','max']))
