"""Full-fold P1-BIC 2x2 generation/stopping experiment. No test labels in selection."""
import sys,ctypes,json,os
from pathlib import Path
import numpy as np
from scripts.e123_cost import context,BASE,P1,OUT,run,save,SEEDS,OPTIONS,score,ROOT,SOURCES,file_hash
from scripts.g1_balls import ProposalTree
from gbfs.balls import BallTree
from scripts.e123_regions import contribution

METHODS=('P1','Stop','G1','Combined','Tip','G1-Tip')
def read(p): return json.loads(p.read_text())
def parts(ds,s,f,k):
    key,path,sha,tr,te,y,ref,z=context(ds,s,f)
    src=P1/ds/key/'100'
    with np.load(src.parent/'sampling.npz') as a:
        assert np.array_equal(a['dev'],tr) and np.array_equal(a['test'],te)
    fit=read(src/'fit.json')
    assert fit['names']==ref['names']
    ix=ref['ranks']['CMIM']['order'][:k-1]
    assert [fit['names'][i] for i in ix]==fit['order'][:k-1]
    q,qt=[np.load(src/(name+'.npy'),mmap_mode='r') for name in ['q','testq']]
    assert q.shape==(len(fit['names']),len(tr)) and qt.shape[1]==len(te)
    return src,sha,tr,te,y,z,q,qt,fit['names'],ix

def prune(tree,g,y,half,terminal=False):
    # Loss in each held-out half with class probabilities from the other half.
    c=int(y.max()+1)
    hist=np.bincount((2*g+half)*c+y,minlength=tree.n_leaves*2*c).reshape(-1,2,c)
    def loss(a):
        prob=(a[::-1]+.5)/(a[::-1].sum(1,keepdims=True)+.5*c)
        return -(a*np.log2(prob)).sum(1)
    events=[]
    def walk(pos):
        node=tree.nodes[pos]
        if isinstance(node,int):return hist[node],[[node]]
        a,l=walk(node[2]); b,r=walk(node[3])
        support=int(min(a.sum(1).min(),b.sum(1).min()))
        gain=loss(a+b)-loss(a)-loss(b)
        code='support' if support<8 else 'risk' if min(gain)<=0 else 'keep'
        events.append((pos,code,support,*gain))
        cherry=all(isinstance(tree.nodes[i],int) for i in node[2:])
        collapse=code!='keep' and (not terminal or cherry)
        return a+b,[sum(l+r,[])] if collapse else l+r
    counts,groups=walk(0)
    assert counts.sum()==len(y)
    mapping=np.full(tree.n_leaves,-1,dtype=int)
    for i,leaves in enumerate(groups):mapping[leaves]=i
    assert mapping.min()==0 and len(events)==tree.n_leaves-1
    return mapping,events

def select(task):
    ds,s,f,k=task
    src,sha,tr,te,y,z,q,qt,names,ix=parts(*task)
    groups=np.load(BASE/ds/'groups.npy',mmap_mode='r')[tr]
    ids,rev=np.unique(groups,return_inverse=True)
    half=(np.random.default_rng(71000+s+f).permutation(len(ids))%2)[rev.ravel()]
    yt=y[tr].astype(int)
    a=np.ascontiguousarray(q[ix].T,dtype=float)
    scale=np.maximum(1.,a.max(0));a/=scale
    b=np.ascontiguousarray(qt[ix].T,dtype=float)/scale
    h=ctypes.CDLL(str((BASE/'counts.so').resolve()));h.gains.restype=None
    data=dict(ds=ds,seed=s,fold=f,k=k,train=len(tr),test=len(te),sha=sha,prefix=[names[i] for i in ix],
              halves=np.bincount(half).tolist(),methods={},events={})
    dest=OUT/('_'.join(map(str,task)))
    routes={}
    for name,alt,cls in [('P1','Stop',BallTree),('G1','Combined',ProposalTree)]:
        tree=cls(**dict(OPTIONS,purity_mode='bic')).fit(a,yt)
        g=tree.predict(a);v=tree.predict(b)
        if name=='P1': old=g;oldv=v
        else:
            parent=np.empty(tree.n_leaves,int);parent[g]=old
            assert np.array_equal(parent[g],old) and np.array_equal(parent[v],oldv)
        mapping,events=prune(tree,g,yt,half)
        data['events'][name]=events
        tip,_=prune(tree,g,yt,half,terminal=True)
        for method,t,u in [(name,g,v),(alt,mapping[g],mapping[v]),
                           ('Tip' if name=='P1' else 'G1-Tip',tip[g],tip[v])]:
            vals=score(q,yt,t,[None],ix,h)
            best=float(vals.max())
            ties=np.flatnonzero(vals>=best-1e-10);j=int(ties[0])
            if method=='P1' and k in (5,8,12):
                rec=read(src/f'picks_{k}.json')['refit']
                r=next(r for r in rec['rows'] if r['method']=='GB')
                assert r['field']==names[j] and rec['prefix']==data['prefix'] and abs(best-r['score'])<1e-8
            m=int(t.max()+1)
            bits=contribution(t,yt,np.zeros(len(t),int),q[j],m)
            assert abs(bits.sum()-best)<1e-8
            size=np.bincount(t)
            assert size.min()>=32
            peak=int(bits.argmax())
            data['methods'][method]=dict(j=j,field=names[j],score=best,ties=len(ties),m=m,top=peak,
                support=size.tolist(),bits=bits.tolist(),stops=tree.stops,
                positive=int((bits>1e-10).sum()),share=bits[peak]/best if best>1e-10 else None)
            routes[method]=u.astype(np.int32)
    np.savez(dest.with_suffix('.npz'),**routes)
    save(dest.with_suffix('.json'),data)
    return task

if __name__=='__main__':
    for ds,(fn,n,c,digest) in SOURCES.items():
        assert file_hash(ROOT/fn)==digest
        print(ds,n,digest)
    tasks=[(d,s,f,k) for k in [5,8,2,3,12] for s in SEEDS for f in (1,2,3) for d in ['X','Edge']]
    run(select,tasks,14)
    save(OUT/'complete.json',dict(tasks=len(tasks)))
