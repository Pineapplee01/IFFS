"""Export aggregate charts and overlap on shared held-out anchors, never raw rows."""
from itertools import combinations
from pathlib import Path
import json,sys,zipfile
import numpy as np
from scripts.e123_cost import context,BASE,OPTIONS,BallTree,save,SEEDS

def space(ds):
    key,p,sha,tr,te,y,ref,z=context(ds,42,1)
    ix=ref['ranks']['V5']['order'][:2]
    a=z[ix].T[tr].copy()
    cells=np.rint(a*150).astype(int)
    points,counts=np.unique(cells,axis=0,return_counts=True)
    result=dict(ds=ds,n=len(tr),fields=[ref['names'][i] for i in ix],
                points=np.column_stack([points/150,counts]).tolist(),trees={})
    for mode in ['gain','bic','geometry']:
        t=BallTree(**dict(OPTIONS,purity_mode='gain' if mode=='geometry' else mode)).fit(a,None if mode=='geometry' else y[tr])
        g=t.predict(a)
        if mode=='gain': assert t.n_leaves==ref['ranks']['V5']['trace'][2][0]
        nodes=[i if isinstance(i,int) else [i[0].tolist(),i[1].tolist(),i[2],i[3]] for i in t.nodes]
        result['trees'][mode]=dict(nodes=nodes,stops=t.stops,size=np.bincount(g).tolist())
    return result

def overlap(d):
    groups={}
    for file in d.glob('*_*_*.json'):
        for r in json.loads(file.read_text()):
            groups.setdefault((r['ds'],r['k'],r['mode']),[]).append(r)
    assert len(groups)==20
    rows=[]
    for (ds,k,mode),items in groups.items():
        assert len(items)==15
        masks={}
        for r in items:
            s,f=r['seed'],r['fold']
            path=d/f'{ds}_{s}_{f}_{k}_{mode}.npy'
            test=np.load(BASE/ds/f'{s}_{f}.npy')==2
            if not path.exists():
                assert r['groups']==1 or r['total']<=1e-10
                continue
            top=np.zeros_like(test)
            top[np.load(path)]=True
            assert not (top&~test).any() and top.sum()==r['top_n']
            masks[s,f]=(test,top,r['fields'],r['control'])
        for (s,f),(t,h) in combinations(sorted(masks),2):
            if s==t: continue
            a,b,x,ctrl=masks[s,f];u,v,z,c=masks[t,h]
            common=a&u
            n=int(common.sum())
            union=int(((b|v)&common).sum())
            rows.append(dict(ds=ds,k=k,mode=mode,s=s,f=f,t=t,h=h,anchors=n,union=union,
                field_match=x[-1]==z[-1],exact=x==z and ctrl==c,
                jaccard=int((b&v).sum())/union if union else None))
    return rows

if __name__=='__main__':
    root=Path(sys.argv[1])
    if 'space' in sys.argv:
        save(root/'space.json',[space(d) for d in ['X','Edge']])
    else:
        assert json.loads((root/'complete.json').read_text())['tasks']==120
        save(root/'overlap.json',overlap(root))
        with zipfile.ZipFile(root/'aggregates.zip','x',zipfile.ZIP_DEFLATED) as archive:
            for p in root.glob('*.json'): archive.write(p,p.name)
        print('aggregate export complete')