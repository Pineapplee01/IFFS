"""Replay a gain explanation and retain aggregate, non-record-level evidence only."""
import json
import numpy as np
from scripts.natural_pair import context,OUT,save,encode,Grouping,OPTIONS
from gbfs.information import conditional_entropy

def run(ds,seed,fold,mode,step):
    key,p,sha,tr,te,y,r,z=context(ds,seed,fold)
    hist=json.loads((OUT/f'{ds}_{key}_rank_{mode}.json').read_text())
    item=hist['details'][str(step)]
    selection=hist['order'][:step-1]
    target=hist['order'][step-1]
    meta=json.loads((p/'registry.json').read_text())
    labels=meta['labels']
    _,q,names,_=encode(np.load(p/'data.npy',mmap_mode='r'),tr,meta['names'])
    x=z[selection].T.copy()
    control=names.index(item['control'])
    model=Grouping('geometry' if mode=='geometry' else 'purity',OPTIONS,42).fit(x[tr],y[tr])
    leaf=item['top_group']
    group=model.predict(x)
    def routes(node=0):
        v=model.tree.nodes[node]
        if isinstance(v,int):return [] if v==model.occupied[leaf] else None
        a,b,l,r=v
        for child,op in ((l,'<='),(r,'>')):
            rest=routes(child)
            if rest is not None:
                return [dict(coef=(2*(b-a)).tolist(),op=op,rhs=float(b@b-a@a))]+rest
        return None
    path=routes()
    assert path is not None
    mask=group[tr]==leaf
    assert mask.sum()==item['top_support']
    counts=np.bincount(y[tr][mask],minlength=len(labels))
    assert counts.tolist()==item['class_counts']
    c=q[control,mask].astype(int)
    j=q[target,mask].astype(int)
    yc=y[tr][mask]
    before=conditional_entropy(yc,c,len(labels))
    after=conditional_entropy(yc,c*(int(j.max())+1)+j,len(labels))
    assert abs((before-after)*mask.mean()-item['top_bits'])<1e-8
    local={}
    for v in np.unique(j):
        ct=np.bincount(yc[j==v],minlength=len(labels))
        local[int(v)]={labels[i]:int(ct[i]) for i in np.flatnonzero(ct)}
    held=np.bincount(y[te][group[te]==leaf],minlength=len(labels))
    return dict(ds=ds,seed=seed,fold=fold,mode=mode,step=step,sha=sha,
                prefix=[names[i] for i in selection],path=path,training=item,labels=labels,
                local_conditional_entropy_before=before,local_conditional_entropy_after=after,
                training_counts_by_code=local,test_support=int(held.sum()),test_counts=held.tolist())

if __name__=='__main__':
    cases=[run(ds,42,1,m,k) for ds in ('Edge','X') for m in ('V5','geometry') for k in (5,8)]
    save(OUT/'cases.json',cases)
