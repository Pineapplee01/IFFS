"""Supplementary source-host shift. Hosts never used as predictors. No raw identifiers exported."""
import ctypes,ipaddress,json
import numpy as np
import pandas as pd
from scripts.e123_cost import BASE,ROOT,SOURCES,OUT,save,OPTIONS,BallTree,score,encode
from scripts.e123_regions import contribution
from scripts.safe_rank import rank
from scripts.p1_curve import heldout_codes,CATS

def valid(s):
    try:
        a=ipaddress.ip_address(s.strip())
        return a.version==4 and not a.is_unspecified and not a.is_multicast
    except ValueError: return False

def shift(ds):
    root=BASE/ds
    meta=json.loads((root/'registry.json').read_text())
    x,y,groups=[np.load(root/(n+'.npy'),mmap_mode='r') for n in ['data','y','groups']]
    host,label=('Scr_IP','class1') if ds=='X' else ('ip.src_host','Attack_type')
    raw=pd.read_csv(ROOT/SOURCES[ds][0],usecols=[host,label],dtype=str,keep_default_na=False)
    assert np.array_equal(pd.Categorical(raw[label].str.strip(),categories=meta['labels']).codes,y)
    source=raw[host].str.strip()
    ok=source.map({s:valid(s) for s in source.unique()}).to_numpy()
    h=ctypes.CDLL(str((BASE/'counts.so').resolve()))
    h.gains.restype=None
    rows=[]
    for num,target in enumerate(source[ok].value_counts().index[:3],1):
        mask=(source==target).to_numpy()
        te=np.flatnonzero(mask)
        tr=np.flatnonzero(ok&~mask&~np.isin(groups,np.unique(groups[te])))
        assert not np.intersect1d(groups[tr],groups[te]).size and not mask[tr].any()
        z,q,names,params=encode(x,tr,meta['names'])
        for name in CATS.intersection(names):
            v=x[meta['names'].index(name),tr]
            params[name]['mode']=int(np.bincount(v[np.isfinite(v)].astype(int)).argmax())
        qt=heldout_codes(x,tr,te,meta['names'],names,params,q)
        train=np.ascontiguousarray(z[:,tr])
        yt,yv=y[tr].astype(int),y[te].astype(int)
        for mode in ['V5','P1-BIC']:
            order,_=rank(train,q,yt,'V5' if mode=='V5' else 'CMIM',8,h)
            for k in [5,8]:
                pre=order[:k-1]
                if mode=='V5':
                    a=train[pre].T.copy(); b=z[pre].T[te].copy()
                    tree=BallTree(**OPTIONS).fit(a,yt)
                else:
                    scale=np.maximum(q[pre].max(1),1).astype(float)
                    a=np.ascontiguousarray(q[pre].T/scale); b=np.ascontiguousarray(qt[pre].T/scale)
                    tree=BallTree(**dict(OPTIONS,purity_mode='bic')).fit(a,yt)
                g,v,m=tree.predict(a),tree.predict(b),tree.n_leaves
                if mode=='V5':
                    j=order[k-1]
                    vals=[contribution(g,yt,q[i],q[j],m).sum() for i in pre]
                    ctrl=pre[int(np.flatnonzero(np.array(vals)<=min(vals)+1e-10)[0])]
                else:
                    scores=score(q,yt,g,[None],pre,h)
                    j=int(np.flatnonzero(scores>=scores.max()-1e-10)[0]);ctrl=None
                bits,test=[contribution(route,labels,codes[ctrl] if ctrl is not None else np.zeros(len(labels),int),
                            codes[j],m) for route,labels,codes in [(g,yt,q),(v,yv,qt)]]
                top=int(np.argmax(bits))
                rows.append(dict(ds=ds,host_rank=num,mode=mode,k=k,train=len(tr),test=len(te),invalid=int((~ok).sum()),
                    excluded_overlap=int(ok.sum()-len(tr)-len(te)),train_classes=len(np.unique(yt)),test_classes=len(np.unique(yv)),
                    field=names[j],groups=m,train_share=bits[top]/bits.sum() if bits.sum()>1e-10 else None,
                    test_share=test[top]/test.sum() if test.sum()>1e-10 else None,train_n=int((g==top).sum()),
                    test_n=int((v==top).sum()),train_bits=bits[top],test_bits=test[top]))
        save(OUT/(ds+'.json'),rows)
        print(ds,num,len(tr),len(te),flush=True)
if __name__=='__main__':
    for ds in ['Edge','X']: shift(ds)
    save(OUT/'complete.json',dict(tasks=24))