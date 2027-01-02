"""E1/E2. Fit on development records only. Only grouped statistics leave the host."""
import json,sys
import pandas as pd
import numpy as np
from scipy.spatial import cKDTree
from sklearn.ensemble import RandomForestClassifier
from scripts.e123_cost import BASE,context,SEEDS,OUT,save,P1,run,OPTIONS,BallTree
from scripts.p2_leaves import bits_by_leaf
from scripts.full_methods import FullGeometry

def contribution(g,y,ctrl,cand,m):
    parent=g*512+ctrl.astype(np.int64)+1
    raw=bits_by_leaf(g,parent,y,m)-bits_by_leaf(g,parent*512+cand.astype(np.int64)+1,y,m)
    assert raw.min()>-1e-9
    return np.maximum(0,raw)

def purity(g,y,m,c):
    counts=np.bincount(g*c+y,minlength=m*c).reshape(m,c)
    return counts.max(1).sum()/len(y),counts.argmax(1)

def matrix(y,p,c):
    return np.bincount(y*c+p,minlength=c*c).reshape(c,c)

def metrics(mat):
    n=mat.sum(1)
    recall=mat.diagonal()/np.maximum(1,n)
    return np.mean(2*mat.diagonal()/np.maximum(1,n+mat.sum(0))),recall

def experiment(model,x,y,pred,high,low,seed,c):
    n=min(5000,len(high),len(low),len(y)//10)
    if n<32: return []
    full=matrix(y,pred,c)
    f,rec=metrics(full)
    rows=[]
    for rep in range(5):
        rng=np.random.default_rng(seed+rep)
        sets=[rng.choice(a,n,replace=False) for a in (high,low,len(y))]
        order=rng.permutation(n)
        b=x[np.concatenate(sets)].copy()
        b[:,-1]=b[:,-1].reshape(3,n)[:,order].ravel()
        perturbed=model.predict(b).reshape(3,n)
        for i,(arm,ix) in enumerate(zip(['high','low','random'],sets)):
            new=full-matrix(y[ix],pred[ix],c)+matrix(y[ix],perturbed[i],c)
            ff,rr=metrics(new)
            rows.append(dict(arm=arm,rep=rep,n=n,changed=np.mean(b[i*n:(i+1)*n,-1]!=x[ix,-1]),
                 f1_drop=100*(f-ff),accuracy_drop=100*(np.mean(pred[ix]==y[ix])-np.mean(perturbed[i]==y[ix])),
                 recall_drop=(100*(rec-rr)).tolist()))
    return rows

def projection(a,g,t,top):
    # PCA on all training records in the exact coordinates used by this tree.
    w,v=np.linalg.eigh(np.cov(a.T))
    axes=v[:,::-1][:,:2]
    xy=(a-a.mean(0,dtype=float))@axes
    # Aggregate occupied cells only, with actual ancestor id and dominant share.
    span=np.maximum(np.ptp(xy,axis=0),1e-10)
    cell=np.minimum(99,((xy-xy.min(0))/span*100).astype(int))
    grid=cell[:,0]*100+cell[:,1]
    levels=[]
    for depth in [0,1,3,99]:
        route=np.zeros(t.n_leaves,int)
        stack=[(0,0,None)]
        while stack:
            pos,h,anc=stack.pop()
            node=t.nodes[pos]
            if h==depth: anc=pos
            if isinstance(node,int): route[node]=pos if anc is None else anc
            else: stack.extend([(i,h+1,anc) for i in node[2:]])
        pairs,counts=np.unique(grid*(len(t.nodes)+1)+route[g],return_counts=True)
        mass=np.bincount(grid)
        cells={}
        for key,n in zip(pairs,counts):
            j,group=divmod(int(key),len(t.nodes)+1)
            if j not in cells or cells[j][3]<n: cells[j]=[j,group,int(mass[j]),int(n)]
        levels.append(dict(groups=len(np.unique(route)),top=int(route[top]),cells=list(cells.values())))
    return dict(variance=(w[::-1][:2]/w.sum()).tolist(),axes=axes.tolist(),origin=xy.min(0).tolist(),span=span.tolist(),levels=levels)

def sfs_route(a,b,y):
    lab,cnt=np.unique(y,return_counts=True)
    ix=np.argsort(-cnt,kind='stable')
    table=pd.DataFrame(a.astype(float))
    table['label']=y
    gb=FullGeometry(table,[1]*a.shape[1],list(range(a.shape[1])),lab[ix],cnt[ix])
    gb.run()
    centers=np.stack([ball.GB_c for ball in gb.GB_list])
    tree=cKDTree(centers)
    return tree.query(a)[1],tree.query(b)[1],len(centers)

def one(task):
    ds,s,f,k,branch=task
    key,path,sha,tr,te,y,ref,z=context(ds,s,f)
    base=P1/ds/key/'100'
    assert json.loads((base/'fit.json').read_text())['names']==ref['names']
    with np.load(base.parent/'sampling.npz') as split:
        assert np.array_equal(tr,split['dev']) and np.array_equal(te,split['test'])
    names=ref['names']
    q,qt=[np.load(base/(p+'.npy'),mmap_mode='r') for p in ['q','testq']]
    yt,yv=y[tr].astype(int),y[te].astype(int)
    c=int(y.max()+1)
    if branch=='V5':
        order=ref['ranks']['V5']['order'][:k]
        expected=ref['ranks']['V5']['trace'][k-1][1]
        modes=['gain','geometry','bic','SFS-centres']
    else:
        pick=json.loads((base/f'picks_{k}.json').read_text())['refit']
        item=next(r for r in pick['rows'] if r['method']=='GB')
        expected=item['score']
        order=[names.index(n) for n in pick['prefix']+[item['field']]]
        modes=['P1-BIC']
    prefix,j=order[:-1],order[-1]
    train=z[order].T[tr].copy()
    test=z[order].T[te].copy()
    a,b=train[:,:-1].copy(),test[:,:-1].copy()
    if branch!='V5':
        scale=np.maximum(1,q[prefix].max(1)).astype(float)
        a=np.ascontiguousarray(q[prefix].T/scale)
        b=np.ascontiguousarray(qt[prefix].T/scale)
    clf=RandomForestClassifier(n_estimators=64,class_weight='balanced',random_state=s,n_jobs=1).fit(train,yt)
    pred=clf.predict(test)
    basef=metrics(matrix(yv,pred,c))[0]
    out=[]
    labels=json.loads((path/'registry.json').read_text())['labels']
    for mode in modes:
        if mode=='SFS-centres':
            g,v,m=sfs_route(a,b,yt)
            stops={}
        else:
            t=BallTree(**dict(OPTIONS,purity_mode='gain' if mode in ('geometry','gain') else 'bic'))
            t.fit(a,None if mode=='geometry' else yt)
            g,v,m=t.predict(a),t.predict(b),t.n_leaves
            stops=t.stops
            assert sum(stops.values())==m
        if mode=='gain':
            values=[contribution(g,yt,q[i],q[j],m).sum() for i in prefix]
            control=prefix[int(np.flatnonzero(np.array(values)<=min(values)+1e-10)[0])]
        if mode=='P1-BIC': control=None
        bits,held=[contribution(group,yy,codes[control] if control is not None else np.zeros(len(yy),int),
                    codes[j],m) for group,yy,codes in [(g,yt,q),(v,yv,qt)]]
        if mode in ('gain','P1-BIC'): assert abs(bits.sum()-expected)<1e-8,(task,bits.sum(),expected)
        n=np.bincount(g,minlength=m); nv=np.bincount(v,minlength=m)
        ix=np.flatnonzero(n)
        top=int(np.argmax(bits))
        low_order=ix[np.argsort(np.round(bits[ix],12),kind='stable')]
        low_order=low_order[(low_order!=top)&(bits[low_order]<bits[top]-1e-10)]
        low=low_order[:np.searchsorted(n[low_order].cumsum(),len(yt)*.2)+1]
        hi=np.flatnonzero(v==top); lo=np.flatnonzero(np.isin(v,low))
        pur,maj=purity(g,yt,m,c)
        maj[n==0]=np.bincount(yt).argmax()
        assert not np.intersect1d(hi,lo).size
        changes=experiment(clf,test,yv,pred,hi,lo,10000*s+100*f+10*k,c) if len(ix)>1 and bits.sum()>1e-10 else []
        row=dict(ds=ds,seed=s,fold=f,k=k,branch=branch,mode=mode,sha=sha,train=len(tr),test=len(te),
            fields=[names[i] for i in order],control=names[control] if control is not None else None,
            groups=len(ix),stops=stops,purity=pur,root=np.bincount(yt).max()/len(yt),
            test_majority=np.mean(maj[v]==yv),test_root=np.mean(yv==np.bincount(yt).argmax()),
            size=np.percentile(n[ix],[0,25,50,75,100]).tolist(),positive=int((bits>1e-10).sum()),
            empty_test=int((nv[ix]==0).sum()),total=bits.sum(),test_total=held.sum(),top=top,
            share=bits[top]/bits.sum() if bits.sum()>1e-10 else None,
            test_share=held[top]/held.sum() if held.sum()>1e-10 else None,
            top_n=len(hi),low_n=len(lo),baseline=basef,changes=changes,labels=labels,
            leaves=[(i,n[i],nv[i],bits[i],held[i]) for i in ix])
        if s==42 and f==1 and mode!='SFS-centres':
            row['projection']=projection(a,g,t,top)
        if len(ix)>1 and bits.sum()>1e-10:
            np.save(OUT/f'{ds}_{s}_{f}_{k}_{mode}.npy',te[hi])
        out.append(row)
    save(OUT/('_'.join(map(str,task))+'.json'),out)
    return task

if __name__=='__main__':
    tasks=[(ds,s,f,k,b) for s in SEEDS for f in [1,2,3] for k in [5,8]
           for b in ['V5','P1'] for ds in ['X','Edge']]
    if 'smoke' in sys.argv: tasks=tasks[:4]
    run(one,tasks,4 if 'smoke' in sys.argv else 16)
    save(OUT/'complete.json',dict(tasks=len(tasks)))
