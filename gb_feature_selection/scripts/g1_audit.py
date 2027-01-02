"""Recompute frozen G1 scores and quantify where old leaves were actually refined."""
import argparse
import gzip
import json
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed

from gbfs.information import gain, conditional_entropy
from scripts.g1_generation import C1, c, make_trees, read, sha, score
from scripts.c1_audit import combine, reencode, independent_mode
from scripts.p1_support import ids
from scripts.p2_leaves import bits_by_leaf

FOCUS=('GB','G1','GB_guard','G1_guard','joint')
FIELDS=('tcp.checksum','icmp.checksum','udp.stream','http.request.method','http.request.version',
        'Des_port','Avg_num_Proc/s')


def support(g,field,gv,signed):
    # Disjoint code 0 for unseen categories; no support from evaluation labels.
    bins=max(int(field.max()),int(signed.max()))+2
    count=int(g.max())+1
    counts=np.bincount(g*bins+field+1,minlength=count*bins)
    n=counts[gv*bins+signed+1]
    return dict(low=float(np.mean(n<5)),zero=float(np.mean(n==0)))


def compare_gains(y,q,g,h,idx,ids_old,ids_new):
    num=int(y.max())+1
    for groups,truth in [(g,ids_old),(h,ids_new)]:
        entropy=conditional_entropy(y,groups,num)
        for i in idx:
            b=gain(y,groups,q[i],num,entropy,int(q[i].max())+1)
            assert abs(b-truth[i])<1e-8


def check_gates(q,sv,y,yv,prefix,valid,names,f,side,h,hv,fields):
    record=f['inner'][side]['G1']
    cols=[combine(h,q[i]) for i in prefix]
    nc=int(y.max())+1
    ent=[conditional_entropy(y,z,nc) for z in cols]
    for name in fields:
        j=names.index(name)
        i=f['candidates'].index(name)
        fit=[gain(y,z,q[j],nc,t,int(q[j].max())+1) for z,t in zip(cols,ent)]
        assert abs(min(fit)-record['minimum'][i])<1e-8
        ctrl=record['control'][i]
        assert fit[prefix.index(ctrl)]<=min(fit)+1.1e-10
        assert record['valid'][i]==(name in valid and names[ctrl] in valid)
        after=gain(yv,combine(hv,sv[ctrl]+1),sv[j]+1,int(yv.max())+1,radix=int(sv[j].max())+2)
        assert abs(after-record['after'][i])<1e-8
        stat=independent_mode(q[ctrl],q[j],sv[ctrl],sv[j])
        assert stat==tuple(record[key][i] for key in ('err','base_err','support'))
    return len(fields)


def inspect_stage(q,y,g,h,s,states,names,u,fields,labels,lib,by_region,expected):
    """Decompose H and gains in mutually exclusive regions of the OLD tree."""
    reason,region=np.unique(np.asarray(states),return_inverse=True)
    region=region.ravel()
    loc=region[g]
    L=len(reason)
    def ent(a):
        return bits_by_leaf(loc,a,y,L)
    joint=ids(q,s)
    H0,H1,HJ=ent(g),ent(h),ent(joint)
    assert (H0-H1).min()>-1e-8 and (H1-HJ).min()>-1e-8
    mass=np.bincount(loc,minlength=L)/len(y)
    counts=np.bincount(region,minlength=L)
    stats=dict(n=len(y),old=int(np.unique(g).size),new=int(np.unique(h).size),
               prior_h=float(H0.sum()),new_h=float(H1.sum()),joint_h=float(HJ.sum()),
               lost_old=float((H0-HJ).sum()),lost_new=float((H1-HJ).sum()),
               recovered=float((H0-H1).sum()),accepted_mass=float(mass[reason=='accepted'].sum()))
    for name,v in zip(reason,H0-H1):
        if name!='accepted':
            assert abs(v)<1e-8
    columns={'mass':mass,'prior_h':H0,'new_h':H1,'joint_h':HJ}
    if 'DDoS_UDP' in labels:
        d1=y==labels.index('DDoS_ICMP')
        d2=y==labels.index('DDoS_UDP')
        columns['pair_total']=np.bincount(loc[d1|d2],minlength=L)
        for key,z in [('old',g),('new',h)]:
            n=int(z.max())+1
            mixed=(np.bincount(z[d1],minlength=n)>0)&(np.bincount(z[d2],minlength=n)>0)
            columns['mixed_'+key]=np.bincount(loc[(d1|d2)&mixed[z]],minlength=L)
    old=score(q,y,g,[None],s,lib)
    new=score(q,y,h,[None],s,lib)
    if expected is not None:
        for truth,actual in zip(expected,(old,new)):
            np.testing.assert_allclose(truth,actual[u],atol=1e-9,rtol=0)
    compare_gains(y,q,g,h,[names.index(a) for a in fields],old,new)
    stats.update(B0=old[u].tolist(),B1=new[u].tolist())
    if by_region:
        for field in fields:
            i=names.index(field)
            for label,z,H,b in (('old',g,H0,old),('new',h,H1,new)):
                add=H-ent(combine(z,q[i]))
                assert abs(float(add.sum())-b[i])<1e-8
                assert np.all(np.abs(add[reason!='accepted']-
                       columns.get('old/'+field,add)[reason!='accepted'])<1e-8)
                columns[label+'/'+field]=add
        stats['regions']=[dict(state=str(state),leaves=int(counts[i]),
                                **{k:float(x[i]) for k,x in columns.items()})
                          for i,state in enumerate(reason)]
    return stats


def inspect_direction(q,sv,y,yv,valid,names,old,f,side,labels,lib,held):
    s=[names.index(n) for n in f['prefix']]
    u=[names.index(n) for n in f['candidates']]
    fields=sorted({f['methods'][m]['field'] for m in FOCUS} | (set(FIELDS)&set(f['candidates'])))
    x,z,g,h,gv,hv,trace=make_trees(q,s,y,sv)
    assert trace==f['traces'][side]
    states=trace['states']
    if side=='full':
        prev,current=old['full']['GB'],f['full']['G1']
        checked=0
        expect=None
    else:
        prev,current=old['inner'][side]['GB'],f['inner'][side]['G1']
        expect=(prev['checked'],current['checked'])
        checked=check_gates(q,sv,y,yv,s,valid,names,f,side,h,hv,fields)
    assert trace['before']==prev['fingerprint'] and trace['after']==current['fingerprint']
    qv=np.ascontiguousarray(sv+1,dtype=np.uint8)
    assert np.array_equal(qv.astype(np.int16)-1,sv)
    fit=inspect_stage(q,y,g,h,s,states,names,u,fields,labels,lib,side=='full',(prev['fit'],current['fit']))
    val=inspect_stage(qv,yv,gv,hv,s,states,names,u,fields,labels,lib,side=='full',expect)
    # Check additive equality for all observed held-out choices with the joint probe.
    if side=='full':
        a=ids(qv,s)
        nc=int(yv.max())+1
        start=conditional_entropy(yv,a,nc)
        for name,record in held.items():
            j=names.index(name)
            observed=start-conditional_entropy(yv,combine(a,qv[j]),nc)
            assert abs(observed-record['gain'])<1e-8
    cov={}
    for name in fields:
        j=names.index(name)
        cov[name]=dict(old=support(g,q[j],gv,sv[j]),new=support(h,q[j],hv,sv[j]))
        assert cov[name]['new']['low']+1e-10>=cov[name]['old']['low']
        assert cov[name]['new']['zero']+1e-10>=cov[name]['old']['zero']
    return dict(fit=fit,valid=val,support=cov,checked=checked)

def inspect(root,cfg,base,digest):
    path=root/base
    assert sha(path/'choices.json')==digest
    r=read(path/'choices.json')
    assert sha(C1/base/'choices.json')==r['c1_digest']
    old=read(C1/base/'choices.json')
    ds,p=r['ds'],r['p']
    key=f"{r['seed']}_{r['fold']}"
    meta=read(Path(cfg['source'])/ds/'registry.json')
    names=r['names']
    source=Path(cfg['source'])
    tr,te,half,_,_=c.resolve(source,ds,key,p)
    X=np.load(source/ds/'data.npy',mmap_mode='r')
    y=np.load(source/ds/'y.npy',mmap_mode='r')
    idx=[meta['names'].index(v) for v in names]
    raw=X[np.ix_(idx,tr)]
    labels=cfg['data'][ds]['labels']
    lib=c.lib_for(root)
    cases={k:{} for k in r['cases']}
    for side,m in [('A',half),('B',~half)]:
        q,sv,valid=reencode(raw,names,np.flatnonzero(m),np.flatnonzero(~m))
        for k,f in r['cases'].items():
            cases[k][side]=inspect_direction(q,sv,y[tr[m]],y[tr[~m]],valid,names,
                                  old['cases'][k],f,side,labels,lib,None)
    del raw,q,sv
    qa=np.load(c.P1/base/'q.npy',mmap_mode='r')
    test=np.load(c.P1/base/'testq.npy',mmap_mode='r')
    assert sha(c.P1/base/'q.npy')==r['q_sha256']
    held=read(path/'held.json')
    for k,f in r['cases'].items():
        cases[k]['full']=inspect_direction(qa,test,y[tr],y[te],names,names,old['cases'][k],f,
                                            'full',labels,lib,held[k])
    print('audited',base,flush=True)
    return base,cases


def run(root,jobs):
    cfg=read(root/'config.json')
    assert all(sha(Path(f))==digest for f,digest in cfg['sha256'].items())
    frozen=read(root/'frozen.json')
    assert len(frozen)==(4 if cfg['smoke'] else 150)
    tasks=sorted(frozen.items(),key=lambda t:-(5 if t[0].startswith('X/') else 1)*int(t[0].split('/')[-1]))
    print('begin audit',len(tasks),flush=True)
    result=dict(Parallel(n_jobs=min(len(tasks),jobs),batch_size=1)(
        delayed(inspect)(root,cfg,base,d) for base,d in tasks))
    assert set(result)==set(frozen)
    stats=dict(fits=len(tasks),prefixes=2*len(tasks),inner=4*len(tasks),
               control_checks=sum(w['checked'] for case in result.values() for group in case.values() for w in group.values()),
               old_leaves=sum(g['full']['fit']['old'] for case in result.values() for g in case.values()),
               new_leaves=sum(g['full']['fit']['new'] for case in result.values() for g in case.values()))
    data=dict(summary=stats,frozen=sha(root/'frozen.json'),code=sha(Path(__file__)),
              c1_audit=sha(Path('scripts/c1_audit.py')),leaves=sha(Path('scripts/p2_leaves.py')),records=result)
    dest=root/'g1_audit.json.gz'
    assert not dest.exists()
    dest.write_bytes(gzip.compress(json.dumps(data,ensure_ascii=False,allow_nan=False,
                                            separators=(',',':')).encode(),compresslevel=5,mtime=0))
    print('finished audit',stats,sha(dest),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--jobs',type=int,default=10)
    a=parser.parse_args()
    if not __debug__:
        parser.error('assertions required')
    run(a.root,a.jobs)

