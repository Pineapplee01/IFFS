"""Audit the locked C1 selections and attribute k=8 scores to existing leaves.

Recomputes training and held-out statistics only. No new candidate rankings or classifiers.
"""
import argparse
from collections import Counter
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from gbfs.balls import BallTree
from gbfs.information import conditional_entropy, gain
from scripts.p1_curve import read, save, sha
from scripts.p1_support import ids
from scripts.p2_audit import audit_encoding
from scripts.p2_leaves import reasons, bits_by_leaf

EPS=1e-10


def combine(g,x):
    return pd.factorize(g.astype(np.int64)*(int(x.max())+1)+x)[0]


def reencode(raw,names,tr,val):
    used,qa,sv=audit_encoding(raw,names,tr,val)
    a=np.zeros((len(names),len(tr)),dtype=np.uint8)
    b=np.zeros((len(names),len(val)),dtype=np.int16)
    order=[names.index(f) for f in used]
    a[order]=qa
    b[order]=sv
    return a,b,used


def restore(q,sv,y,prefix,options,check):
    den=np.maximum(1.,q[prefix].max(1))
    train=np.ascontiguousarray(q[prefix].T,dtype=float)/den
    valid=np.ascontiguousarray(sv[prefix].T,dtype=float)/den
    b=BallTree(**options).fit(train,y)
    g=b.predict(train)
    assert b.n_leaves==check['groups']
    assert hashlib.sha256(np.asarray(g,dtype=np.int64).tobytes()).hexdigest()==check['fingerprint']
    return b,train,g,b.predict(valid)


def independent_mode(control,candidate,test_control,test_target):
    # A different implementation from modal_check. Ties use the smallest code.
    pred=np.full(len(test_control),np.bincount(candidate).argmax(),dtype=int)
    total_err=int((pred!=test_target).sum())
    seen=0
    for v in np.unique(control):
        train=candidate[control==v]
        mask=test_control==v
        pred[mask]=np.bincount(train).argmax()
        if len(train)>=8:
            seen+=int(mask.sum())
    return int((pred!=test_target).sum()),total_err,seen


def inner_check(case,names,prefix,q,sv,y,yv,valid,options,side):
    rec=case['inner'][side]['GB']
    _,_,g,gv=restore(q,sv,y,prefix,options,rec)
    qv=sv+1
    train_class=int(y.max())+1
    held_class=int(yv.max())+1
    chosen=sorted({case['methods'][n]['field'] for n in
                  ['GB','GB_min','GB_copy','GB_res','GB_guard','GB_in','GB_review','joint']})
    gr=[combine(g,q[j]) for j in prefix]
    ent=[conditional_entropy(y,v,train_class) for v in gr]
    for f in chosen:
        i=case['candidates'].index(f)
        k=names.index(f)
        fit=[gain(y,v,q[k],train_class,h,int(q[k].max())+1) for v,h in zip(gr,ent)]
        assert abs(min(fit)-rec['minimum'][i])<1e-8
        j=rec['control'][i]
        assert j in prefix and fit[prefix.index(j)]<=min(fit)+EPS+1e-12
        assert rec['valid'][i]==(f in valid and names[j] in valid)
        for groups,attr in [(gv,'checked'),(combine(gv,qv[j]),'after')]:
            v=gain(yv,groups,qv[k],held_class,radix=int(qv[k].max())+1)
            assert abs(v-rec[attr][i])<1e-8
        probe=independent_mode(q[j],q[k],sv[j],sv[k])
        assert probe==tuple(rec[a][i] for a in ('err','base_err','support'))
    return len(chosen)


def inspect_leaves(case,names,prefix,q,y,g,stopped,labels,held,stage):
    n=len(stopped)
    J=ids(q,prefix)
    base=bits_by_leaf(g,g,y,n)
    joint=bits_by_leaf(g,J,y,n)
    mass=np.bincount(g,minlength=n)/len(y)
    parts=dict(mass=mass,h=base,exact_h=joint,loss=base-joint)
    if 'DDoS_UDP' in labels:
        for lab in ('DDoS_UDP','DDoS_ICMP'):
            parts[lab]=np.bincount(g[y==labels.index(lab)],minlength=n)
        parts['mixed_pair_n']=np.where((parts['DDoS_UDP']>0)&(parts['DDoS_ICMP']>0),
                                        parts['DDoS_UDP']+parts['DDoS_ICMP'],0)
    computed={}
    for method,short in [('GB','gb'),('GB_guard','guard'),('joint','j')]:
        field=case['methods'][method]['field']
        idx=case['candidates'].index(field)
        if field not in computed:
            col=q[names.index(field)]
            ctrl=case['full']['GB']['control'][idx]
            gc=combine(g,q[ctrl])
            rb=base-bits_by_leaf(g,combine(g,col),y,n)
            rj=joint-bits_by_leaf(g,combine(J,col),y,n)
            rs=bits_by_leaf(g,gc,y,n)-bits_by_leaf(g,combine(gc,col),y,n)
            assert min(rb.min(),rj.min(),rs.min())>-1e-8
            if stage=='fit':
                assert abs(rb.sum()-case['full']['GB']['fit'][idx])<1e-8
                assert abs(rj.sum()-case['joint'][idx])<1e-8
                assert abs(rs.sum()-case['full']['GB']['minimum'][idx])<1e-8
            else:
                assert abs(rj.sum()-held[field]['gain'])<1e-8
            computed[field]=rb,rj,rs
        for suffix,v in zip(('B','J','R'),computed[field]):
            parts[short+'_'+suffix]=v
    assert parts['loss'].min()>-1e-8 and abs(mass.sum()-1)<1e-8
    reason=np.array([z[0] for z in stopped])
    rows=[]
    for why in np.unique(reason):
        mask=reason==why
        sizes=[small for r,_,small in stopped if r==why and small is not None]
        rows.append(dict(stage=stage,reason=why,leaves=int(mask.sum()),
              proposed_median=float(np.median(sizes)) if sizes else None,
              **{k:float(v[mask].sum()) for k,v in parts.items()}))
    return rows


def inspect(root,cfg,base,digest):
    folder=root/base
    assert sha(folder/'choices.json')==digest
    rec=read(folder/'choices.json')
    held=read(folder/'held.json')['8']
    names=rec['names']
    ds=rec['ds']
    key=f"{rec['seed']}_{rec['fold']}"
    p=rec['p']
    src=Path(cfg['source'])/ds
    one=Path(cfg['p1'])/ds/key
    two=Path(cfg['p2'])/ds/key
    assert sha(one/'sampling.npz')==rec['sampling'] and sha(two/'halves.npz')==rec['halves']
    with np.load(one/'sampling.npz') as a, np.load(two/'halves.npz') as b:
        assert np.array_equal(a['dev'],b['dev'])
        use=a['level']<=p
        tr=a['dev'][use]
        test=a['test']
        ha=b['half'][use]
    groups=np.load(src/'groups.npy',mmap_mode='r')
    assert not np.intersect1d(groups[tr[ha]],groups[tr[~ha]]).size
    assert not np.intersect1d(groups[tr],groups[test]).size
    all_y=np.load(src/'y.npy',mmap_mode='r')
    y=all_y[tr]
    raw_names=read(src/'registry.json')['names']
    raw=np.load(src/'data.npy',mmap_mode='r')
    sample=raw[np.ix_([raw_names.index(f) for f in names],tr)]
    counts=0
    for m,side in [(ha,'A'),(~ha,'B')]:
        qa,sv,available=reencode(sample,names,np.flatnonzero(m),np.flatnonzero(~m))
        for case in rec['cases'].values():
            prefix=[names.index(f) for f in case['prefix']]
            counts+=inner_check(case,names,prefix,qa,sv,y[m],y[~m],available,cfg['options'],side)
    del sample,qa,sv
    q=np.load(one/str(p)/'q.npy',mmap_mode='r')
    signed=np.load(one/str(p)/'testq.npy',mmap_mode='r')
    assert sha(one/str(p)/'q.npy')==rec['q_sha256']
    case=rec['cases']['8']
    ix=[names.index(f) for f in case['prefix']]
    tree,x,g,gv=restore(q,signed,y,ix,cfg['options'],case['full']['GB'])
    stopped=reasons(tree,x,y,g)
    assert Counter(t[0] for t in stopped)==Counter(case['stops'])
    rows=[]
    for stage,code,labels,assignment in [('fit',q,y,g),('test',signed+1,all_y[test],gv)]:
        out=inspect_leaves(case,names,ix,code,labels,assignment,stopped,cfg['data'][ds]['labels'],held,stage)
        rows.extend(out)
    print('audited',base,counts,len(stopped),flush=True)
    return dict(folder=base,winners=counts,leaves=len(stopped),rows=rows)


def run(root,jobs):
    cfg=read(root/'config.json')
    assert all(sha(Path(f))==h for f,h in cfg['sha256'].items())
    frozen=read(root/'frozen.json')
    assert len(frozen)==(4 if cfg['smoke'] else 150)
    tasks=sorted(frozen.items(),key=lambda t:-(5 if t[0].startswith('X/') else 1)*int(t[0].split('/')[-1]))
    print('begin audit',len(tasks),flush=True)
    results=Parallel(n_jobs=min(len(tasks),jobs),batch_size=1)(
        delayed(inspect)(root,cfg,k,v) for k,v in tasks)
    assert len(results)==len(tasks)
    summary=dict(fits=len(results),inner_splits=4*len(results),
                 winner_checks=sum(d['winners'] for d in results),leaves=sum(d['leaves'] for d in results))
    save(root/'audit_c1.json',dict(summary=summary,script=sha(Path(__file__)),
         leaves_script=sha(Path('scripts/p2_leaves.py')),frozen=sha(root/'frozen.json'),records=results))
    print('audited all',summary,sha(root/'audit_c1.json'),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('--jobs',type=int,default=12)
    args=ap.parse_args()
    run(args.root,args.jobs)

