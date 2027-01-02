"""Post-hoc predictability of fixed P2 choices from one prefix field. No label refit."""
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from gbfs.information import conditional_entropy
from scripts.p1_curve import read,sha
from scripts.p2_audit import audit_encoding
from scripts.safe_registry import CATS
from scripts.p2_crossfit import TOL


def modal(a):
    values,counts=np.unique(a,return_counts=True)
    return values[np.argmax(counts)]


def copy_error(s,t,x,y):
    """Fit a deterministic per-value mode. Unknown controls use the training mode."""
    fallback=modal(x)
    pred=np.full(y.shape,fallback)
    for v in np.unique(s):
        pred[t==v]=modal(x[s==v])
    return float((pred!=y).mean()),float((fallback!=y).mean())


def one(root,cfg,row):
    ds,seed,fold,p,side=(row[k] for k in ('ds','seed','fold','p','side'))
    dest=root/ds/f'{seed}_{fold}'
    path=dest/str(p)/(side+'.json')
    assert sha(path)==row['record_sha256']
    case=read(path)['cases']['8']
    src=Path(cfg['source'])/ds
    with np.load(dest/'halves.npz') as h:
        first=h['half'] if side=='A' else ~h['half']
        eligible=h['level']<=p
        tr=h['dev'][eligible&first]
        va=h['dev'][eligible&~first]
    chosen=[case['methods'][m]['selected'] for m in ('GB','joint')]
    fit=row['fit'][chosen[0]]
    low=min(fit[f] for f in case['prefix'])
    control=next(f for f in case['prefix'] if fit[f]<=low+TOL)
    old_names=read(src/'registry.json')['names']
    use=[f for f in old_names if f==control or f in chosen]
    matrix=np.load(src/'data.npy',mmap_mode='r')
    # No other columns need to leave the memory-mapped source.
    sample=matrix[np.ix_([old_names.index(f) for f in use],np.r_[tr,va])]
    names,a,b=audit_encoding(sample,use,np.arange(len(tr)),np.arange(len(tr),len(tr)+len(va)))
    assert names==use
    s,t=a[names.index(control)],b[names.index(control)]
    misses=~np.isfinite(sample[names.index(control),len(tr):])
    out=[]
    for m,f in zip(('GB','joint'),chosen):
        i=names.index(f)
        x,y=a[i],b[i]
        err,base=copy_error(s,t,x,y)
        raw_tr,raw_val=sample[i,:len(tr)],sample[i,len(tr):]
        missing=~np.isfinite(raw_val)
        finite=raw_tr[np.isfinite(raw_tr)]
        fill=modal(finite) if f in CATS else np.median(finite)
        ra,rb=np.where(np.isfinite(raw_tr),raw_tr,fill),np.where(~missing,raw_val,fill)
        raw_err,raw_base=copy_error(s,t,ra,rb)
        entropy=conditional_entropy(y+1,t+1,int(y.max())+2)
        out.append(dict(ds=ds,seed=seed,fold=fold,p=p,side=side,method=m,field=f,control=control,
                   fit_codes=len(np.unique(x)),fit_values=len(np.unique(ra)),h_given_one=entropy,
                   valid_n=len(t),copy_error=err,mode_error=base,raw_copy_error=raw_err,raw_mode_error=raw_base,
                   both_missing=float((missing&misses).mean()),field_missing=float(missing.mean()),
                   control_missing=float(misses.mean()),unknown=float((y<0).mean())))
    return out


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('run',type=Path)
    args=ap.parse_args()
    cfg=read(args.run/'config.json')
    audit=read(args.run/'audit.json')['rows']
    rows=Parallel(n_jobs=10,batch_size=1)(delayed(one)(args.run,cfg,r) for r in audit)
    pd.DataFrame([item for chunk in rows for item in chunk]).to_csv(sys.stdout,index=False)
