"""Post-selection diagnostic for exact zero-gain ties. No refitting or test labels."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


def entropy(y,g):
    # Independent sparse empirical conditional entropy directly from row counts.
    _,counts=np.unique(g,return_counts=True)
    _,joint=np.unique(g.astype(np.int64)*(int(y.max())+1)+y,return_counts=True)
    return float((counts@np.log2(counts)-joint@np.log2(joint))/len(y))


def inspect(q,z,y,ix):
    """For each mixed parent, check if any remaining column can split its rows."""
    assert q.shape[1]==z.shape[1]==len(y)
    _,g=np.unique(q[ix].T,axis=0,return_inverse=True)
    g=g.ravel()
    other=sorted(set(range(len(q)))-set(ix))
    h=entropy(y,g)
    gains=[h-entropy(y,g.astype(np.int64)*(int(q[j].max())+1)+q[j]) for j in other]
    order=np.argsort(g,kind='stable')
    mixed=mixed_n=split_q=split_q_n=split_z=split_z_n=0
    for indices in np.split(order,np.cumsum(np.bincount(g))[:-1]):
        if len(indices)==1 or np.ptp(y[indices])==0:
            continue
        mixed+=1
        mixed_n+=len(indices)
        if np.any(np.ptp(q[np.ix_(other,indices)],axis=1)>0):
            split_q+=1
            split_q_n+=len(indices)
        if np.any(np.ptp(z[np.ix_(other,indices)],axis=1)>0):
            split_z+=1
            split_z_n+=len(indices)
    return dict(empirical_h=h,independent_max=max(gains),mixed=mixed,mixed_n=mixed_n,
                varying_discrete=split_q,rows_varying_discrete=split_q_n,
                varying_scaled=split_z,rows_varying_scaled=split_z_n)


def run(root):
    source=Path(json.loads((root/'config.json').read_text())['source'])
    output=[]
    for path in sorted(root.glob('*/*/*/picks_*.json')):
        ds,key,p,k=path.parts[-4],path.parts[-3],int(path.parts[-2]),int(path.stem.split('_')[-1])
        seed,fold=map(int,key.split('_'))
        for branch,picks in json.loads(path.read_text()).items():
            ref,= [j for j in picks['rows'] if j['method']=='joint']
            if ref['score']>1e-10:
                continue
            names=json.loads((path.parent/'fit.json').read_text())['names']
            ix=[names.index(z) for z in picks['prefix']]
            with np.load(path.parent.parent/'sampling.npz') as rec:
                tr=rec['dev'][rec['level']<=p]
            y=np.load(source/ds/'y.npy')[tr]
            q=np.load(path.parent/'q.npy',mmap_mode='r')
            z=(np.load(source/ds/(key+'_refit.npy'),mmap_mode='r')[:,tr] if p==100 else
               np.load(path.parent/'z.npy',mmap_mode='r')[:,:len(tr)])
            result=inspect(q,z,y,ix)
            assert abs(result['empirical_h']-ref['parent']['h_y'])<1e-9
            assert abs(result['independent_max']-ref['score'])<1e-9
            assert ref['ties']==len(names)-len(ix)
            output.append(dict(ds=ds,seed=seed,fold=fold,p=p,k=k,branch=branch,n=len(y),
                               candidates=ref['ties'],selected=ref['field'],**result))
    df=pd.DataFrame(output)
    df.to_csv(root/'zero_check.csv',index=False)
    print(df.to_string(index=False))


if __name__=='__main__':
    run(Path(sys.argv[1]))

