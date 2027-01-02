"""Post hoc leave-one-field-out retraining on Edge. Every selected field is evaluated."""
from scripts.paired_task import read,save,encode,fit,SEEDS
from scripts.paired_cohort import load
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys,numpy as np,csv
root=Path(sys.argv[1])
out=root/'edge_delete'
out.mkdir()
meta,data,y,g,splits=load('Edge')
rows=[]
for s in SEEDS:
    p=root/f'Edge_{s}'
    tr,va,te=[np.flatnonzero(splits[s]==i) for i in range(3)]
    z,q,names,_=encode(data,tr,meta['names'])
    plan=read(p/'frozen.json')
    assert plan['names']==names and plan['split']==meta['splits'][str(s)]['sha256']
    cols=plan['choices']['M']
    old,=[r for r in map(read,p.glob('*/result.json')) if r['task']=='M' and 'M' in r['methods']]
    rare=np.argsort(np.bincount(y[tr])[1:],kind='stable')[:3]+1
    def scores(r):
        cm=np.array(r['cm'])
        f=200*cm.diagonal()/(cm.sum(0)+cm.sum(1))
        return [f.mean(),f[rare].mean(),*[f[meta['labels'].index(n)] for n in ['MITM','Fingerprinting','Ransomware']]]
    def trial(j):
        dest=out/f'{s}_{j}'
        dest.mkdir()
        ix=[i for i in cols if i!=j]
        r=fit(z[ix].T,y,tr,va,te,s,dest,ix,None)[0]
        save(dest/'result.json',r)
        a=dict(seed=s,dropped=names[j])
        for k,v,b in zip(['F1','rare_F1','MITM','Fingerprinting','Ransomware'],scores(r),scores(old)):
            a[k]=v
            a[k+'_loss']=b-v
        return a
    with ThreadPoolExecutor(3) as pool:rows.extend(pool.map(trial,cols))
    print(s,'done',flush=True)
with (root/'edge_delete.csv').open('x',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
