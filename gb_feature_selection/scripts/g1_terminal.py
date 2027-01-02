"""Post-selection terminal-node audit of the *unchanged* G1 tree. No model or rank search."""
import argparse
import gzip
import json
from pathlib import Path
from collections import Counter
import numpy as np
from joblib import Parallel,delayed
from scripts.g1_balls import ProposalTree
from scripts.g1_generation import read,sha,fingerprint,OPTIONS,c
from scripts.p1_support import ids
from scripts.p2_leaves import bits_by_leaf
from scripts.c1_audit import combine

WATCH={'http.request.method','http.request.version','tcp.checksum','icmp.checksum',
       'udp.stream','Des_port','Avg_num_Proc/s'}


def terminal(tree,train,trace):
    events={a['path']:a for a in trace['events']}
    counts=np.bincount(train)
    reasons=[None]*tree.n_leaves
    info=[None]*tree.n_leaves
    todo=[(0,'r',0)]
    while todo:
        pos,path,depth=todo.pop()
        v=tree.nodes[pos]
        if isinstance(v,int):
            e=events.get(path)
            if counts[v]<64:
                why='size'
            elif depth>=10:
                why='depth'
            elif e is None:
                why='bic'
            else:
                why=e['state']
                assert why in ('indivisible','no_axis','no_valid','rejected')
            reasons[v]=why
            info[v]=dict(leaf=v,path=path,depth=depth,count=int(counts[v]),reason=why,
                         parent=trace['parent'][v],source=trace['states'][trace['parent'][v]])
        else:
            todo.extend([(v[j],path+str(j-2),depth+1) for j in (2,3)])
    freq=Counter(reasons)
    assert freq['size']==tree.stops['size'] and freq['depth']==tree.stops['depth']
    assert freq['bic']+freq['rejected']==tree.stops['bic']
    assert freq['no_axis']+freq['indivisible']+freq['no_valid']==tree.stops['no_split']
    return np.asarray(reasons),info


def measures(stage,h,y,code,names,ix,fields,why,info,labels,details):
    n=len(why)
    joint=ids(code,ix)
    def entropy(z):
        return bits_by_leaf(h,z,y,n)
    base=entropy(h)
    full=entropy(joint)
    parts=dict(mass=np.bincount(h,minlength=n)/len(y),loss=base-full,h=base,exact=full)
    if 'DDoS_UDP' in labels:
        for name in ['DDoS_ICMP','DDoS_UDP']:
            parts[name]=np.bincount(h[y==labels.index(name)],minlength=n)
        a,b=parts['DDoS_ICMP'],parts['DDoS_UDP']
        parts['mix_pair']=np.where((a>0)&(b>0),a+b,0)
    assert parts['loss'].min()>-1e-9
    for field in fields:
        v=code[names.index(field)]
        b=base-entropy(combine(h,v))
        j=full-entropy(combine(joint,v))
        assert min(b.min(),j.min())>-1e-8 and (parts['loss']-(b-j)).min()>-1e-8
        parts['B/'+field]=b
        parts['J/'+field]=j
    rows=[]
    for reason in np.unique(why):
        for refined in (False,True):
            mask=(why==reason)&np.array([(z['source']=='accepted')==refined for z in info])
            if mask.any():
                rows.append(dict(stage=stage,reason=str(reason),refined=refined,leaves=int(mask.sum()),
                    **{key:float(values[mask].sum()) for key,values in parts.items()}))
    leaves=[]
    if details:
        leaves=[dict(meta,stage=stage,**{k:float(v[i]) for k,v in parts.items()}) for i,meta in enumerate(info)]
    return rows,leaves


def check(root,cfg,item,digest):
    d=root/item
    assert sha(d/'choices.json')==digest
    record=read(d/'choices.json')
    ds,p,names=record['ds'],record['p'],record['names']
    key=f"{record['seed']}_{record['fold']}"
    src=Path(cfg['source'])
    tr,te,_,_,_=c.resolve(src,ds,key,p)
    y=np.load(src/ds/'y.npy',mmap_mode='r')
    a=np.load(c.P1/item/'q.npy',mmap_mode='r')
    sv=np.load(c.P1/item/'testq.npy',mmap_mode='r')
    assert sha(c.P1/item/'q.npy')==record['q_sha256']
    results={}
    for k,f in record['cases'].items():
        ix=[names.index(j) for j in f['prefix']]
        x=np.ascontiguousarray(a[ix].T,dtype=float)
        scale=np.maximum(1.,x.max(axis=0))
        x/=scale
        tree=ProposalTree(**OPTIONS).fit(x,y[tr])
        h=tree.predict(x)
        assert fingerprint(h)==f['traces']['full']['after']==f['full']['G1']['fingerprint']
        why,info=terminal(tree,h,f['traces']['full'])
        v=tree.predict(np.ascontiguousarray(sv[ix].T,dtype=float)/scale)
        nameset=set(f['candidates'])
        fields=sorted((WATCH&nameset)|{f['methods'][m]['field'] for m in
                                     ('GB','G1','GB_guard','G1_guard','joint')})
        rows=[]
        sample=[]
        for stage,groups,subset,code in [('fit',h,tr,a),('test',v,te,sv+1)]:
            summary,local=measures(stage,groups,y[subset],code,names,ix,fields,why,info,
                                    cfg['data'][ds]['labels'],ds=='Edge' and k=='8' and p in [1,3])
            assert abs(sum(r['mass'] for r in summary)-1)<1e-8
            if stage=='fit':
                for field in fields:
                    truth=f['full']['G1']['fit'][f['candidates'].index(field)]
                    assert abs(sum(r['B/'+field] for r in summary)-truth)<1e-8
            rows.extend(summary)
            sample.extend(local)
        results[k]=dict(rows=rows,local=sample)
    print('audited',item,flush=True)
    return item,results


def run(root,jobs):
    frozen=read(root/'frozen.json')
    cfg=read(root/'config.json')
    assert all(sha(Path(n))==h for n,h in cfg['sha256'].items())
    assert len(frozen)==(4 if cfg['smoke'] else 150)
    tasks=sorted(frozen.items(),key=lambda x:-int(x[0].split('/')[-1])*(5 if x[0].startswith('X/') else 1))
    records=dict(Parallel(n_jobs=min(len(tasks),jobs),batch_size=1)(
        delayed(check)(root,cfg,k,d) for k,d in tasks))
    data=dict(records=records,script=sha(Path(__file__)),frozen=sha(root/'frozen.json'))
    dest=root/'terminal.json.gz'
    assert not dest.exists() and set(records)==set(frozen)
    dest.write_bytes(gzip.compress(json.dumps(data,ensure_ascii=False,allow_nan=False,
                     separators=(',',':')).encode(),compresslevel=5,mtime=0))
    print('terminal replay',len(records),sha(dest),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('--jobs',type=int,default=6)
    args=ap.parse_args()
    if not __debug__:
        ap.error('assertions required')
    run(args.root,args.jobs)

