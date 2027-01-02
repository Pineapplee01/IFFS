"""Independent P2 input checks and fixed-winner diagnostics. No new selection."""
import argparse
import gzip
import json
from pathlib import Path
import sys

from joblib import Parallel, delayed
import numpy as np
import pandas as pd

from gbfs.balls import BallTree
from gbfs.information import conditional_entropy, gain
from scripts.p1_curve import read, save, sha
from scripts.p1_support import ids, empirical_entropy
from scripts.safe_registry import CATS, SEEDS
from scripts.safe_rank import score, rank
from scripts.p2_crossfit import LEVELS, METHODS, BUDGETS


def audit_encoding(x, names, tr, va):
    """Recreate the two discrete matrices directly, without using the fit wrapper."""
    kept, qa, qb = [],[],[]
    for j,name in enumerate(names):
        a,b = x[j,tr], x[j,va]
        seen = a[np.isfinite(a)]
        if not len(seen) or seen.min()==seen.max():
            continue
        if name in CATS:
            mode = np.argmax(np.bincount(seen.astype(int)))
            vocab = pd.Index(np.unique(seen))
            u,v = (vocab.get_indexer(np.where(np.isfinite(c),c,mode)) for c in (a,b))
        else:
            median = np.median(seen)
            a,b = (np.where(np.isfinite(c),c,median) for c in (a,b))
            unique = np.unique(a)
            if len(unique) <= 10:
                cuts = unique[:-1]
            else:
                cuts=np.unique(np.quantile(a,np.arange(1,10)/10))
                cuts=cuts[(cuts>unique[0]) & (cuts<unique[-1])]
                if not len(cuts):
                    cuts=unique[:1]
            u,v = np.searchsorted(cuts,a),np.searchsorted(cuts,b)
        kept.append(name)
        qa.append(u.astype(np.uint8))
        qb.append(v.astype(np.int16))
    return kept,np.ascontiguousarray(qa),np.ascontiguousarray(qb)


def inspect_winners(q,y,g,j,case,names,stage):
    """Restore one original prefix field at a time to the GB condition."""
    nclasses = int(y.max())+1
    # Frozen routing may leave some fitted leaves empty. Entropy is defined
    # over occupied groups. Relabel only, preserving every sample's membership.
    g = pd.factorize(g)[0]
    joint = case['methods']['joint'][stage]
    gb = case['methods']['GB'][stage]
    jh = empirical_entropy(j,y)
    gh = empirical_entropy(g,y)
    assert abs(jh-joint['profile']['h_y'])<1e-9 and abs(gh-gb['profile']['h_y'])<1e-9
    assert int(g.max())+1 == gb['profile']['groups']
    controls = {'GB':g}
    for name in case['prefix']:
        col = q[names.index(name)]
        controls[name] = pd.factorize(g * (int(col.max())+1)+col)[0]
    result = {}
    for method in METHODS:
        field = case['methods'][method]['selected']
        if field in result:
            continue
        idx=case['candidates'].index(field)
        col=q[names.index(field)]
        radix=int(col.max())+1
        # Iterate only over already selected columns. The controls do not rerank candidates.
        candidate={n:gain(y,group,col,nclasses,radix=radix) for n,group in controls.items()}
        assert abs(candidate['GB']-gb['gains'][idx])<1e-9
        assert abs(gain(y,j,col,nclasses,radix=radix)-joint['gains'][idx])<1e-9
        result[field] = candidate
    return result


def inspect(root,ds,seed,fold,p):
    import ctypes
    cfg=read(root/'config.json')
    source=Path(cfg['source'])/ds
    base=Path(cfg['p1'])/ds/f'{seed}_{fold}'
    dest=root/ds/f'{seed}_{fold}'
    meta=read(dest/'split.json')
    p1=read(base/'sample.json')
    assert sha(dest/'halves.npz')==meta['digest']
    assert sha(base/'sampling.npz')==meta['source_sampling']==p1['indices_sha256']
    assert sha(source/f'{seed}_{fold}.npy')==meta['source_split']==p1['split_sha256']
    split=np.load(source/f'{seed}_{fold}.npy',mmap_mode='r')
    with np.load(dest/'halves.npz') as s, np.load(base/'sampling.npz') as t:
        dev,half=s['dev'],s['half']
        mask=s['level']<=p
        assert np.array_equal(dev[mask],t['dev'][t['level']<=p])
        a,b=dev[mask&half],dev[mask&~half]
    assert np.all(split[np.r_[a,b]] != 2)
    groups=np.load(source/'groups.npy',mmap_mode='r')
    assert not np.intersect1d(groups[a],groups[b]).size
    assert not np.intersect1d(groups[dev],groups[split==2]).size
    x=np.load(source/'data.npy',mmap_mode='r')
    raw_names=read(source/'registry.json')['names']
    labels=np.load(source/'y.npy',mmap_mode='r')
    lib=ctypes.CDLL(str((root/'counts.so').resolve()))
    lib.gains.restype=None
    blocks=[]
    for tr,va,side in [(a,b,'A'),(b,a,'B')]:
        path=dest/str(p)/(side+'.json')
        r=read(path)
        y,yv=labels[tr],labels[va]
        names,q,signed=audit_encoding(x,raw_names,tr,va)
        assert names==r['names']
        qv = np.ascontiguousarray(signed+1,dtype=np.uint8)
        rank_a,_=rank(None,q,y,'CMIM',max(BUDGETS[ds]),lib)
        assert r['order']==[names[j] for j in rank_a]
        for k in BUDGETS[ds]:
            case=r['cases'][str(k)]
            ix=rank_a[:k-1]
            assert case['prefix']==[names[j] for j in ix]
            assert case['candidates']==[name for name in names if name not in case['prefix']]
            if k!=8:
                continue
            scale = np.maximum(1,q[ix].max(1)).astype(float)
            sx=np.ascontiguousarray(q[ix].T,dtype=float)/scale
            vx=np.ascontiguousarray(signed[ix].T,dtype=float)/scale
            gb=BallTree(**cfg['options']).fit(sx,y)
            out=dict(ds=ds,seed=seed,fold=fold,p=p,side=side,record_sha256=sha(path))
            for stage,codes,labels_now,mat in [('fit',q,y,sx),('frozen',qv,yv,vx)]:
                g=gb.predict(mat)
                j=ids(codes,ix)
                for m,groups_now in [('joint',j),('GB',g)]:
                    v=score(codes,labels_now,groups_now,[None],[],lib)
                    actual=[v[names.index(f)] for f in case['candidates']]
                    np.testing.assert_allclose(actual,case['methods'][m][stage]['gains'],rtol=0,atol=1e-9)
                out[stage]=inspect_winners(codes,labels_now,g,j,case,names,stage)
            blocks.append(out)
    return blocks


def audit(root,jobs):
    cfg=read(root/'config.json')
    done=read(root/'done.json')
    assert sha(Path(cfg['p1'])/'config.json')==cfg['p1_config']
    for name,digest in cfg['sha256'].items():
        assert sha(Path(name))==digest,name
    for ds,reg in cfg['data'].items():
        for name,digest in reg['cache'].items():
            assert sha(Path(cfg['source'])/ds/(name+'.npy'))==digest
    tasks = [(ds,s,f,p) for ds in BUDGETS for s in SEEDS for f in (1,2,3) for p in LEVELS]
    if cfg['smoke']:
        tasks=[t for t in tasks if t[1:3]==(42,1) and t[3] != 100]
    tasks.sort(key=lambda z: -(z[3]*(5 if z[0]=='X' else 1)))
    assert len(tasks)*2==done['directions']
    results = Parallel(n_jobs=min(jobs,len(tasks)),batch_size=1)(
        delayed(inspect)(root,*t) for t in tasks)
    rows=[item for group in results for item in group]
    assert len(rows)==done['directions']
    save(root/'audit.json',dict(audit_sha256=sha(Path(__file__)),rows=rows))
    print('audited',len(rows),'directions, encoded features, split identities, CMIM, k=8 joint & GB gains',flush=True)


def export(root):
    items={}
    for pattern in ['config.json','done.json','audit.json','*/*/split.json','*/*/*/A.json','*/*/*/B.json']:
        for path in sorted(root.glob(pattern)):
            key=path.relative_to(root).as_posix()
            items[key]=read(path)
    for row in items['audit.json']['rows']:
        name="{ds}/{seed}_{fold}/{p}/{side}.json".format(**row)
        assert row['record_sha256']==sha(root/name)
    assert len(items)==items['done.json']['directions']+items['done.json']['splits']+3
    sys.stdout.buffer.write(gzip.compress(json.dumps(items,allow_nan=False).encode(),compresslevel=5,mtime=0))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('--jobs',type=int,default=12)
    ap.add_argument('--export',action='store_true')
    params=ap.parse_args()
    if params.export:
        export(params.root)
    else:
        audit(params.root,params.jobs)
