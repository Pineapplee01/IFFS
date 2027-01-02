"""Training-only encoding and conditional gains for the holdout protocol."""
import ctypes

import numpy as np
import pandas as pd

from gbfs.information import global_bins
from .cohort import CATS

OPTIONS = dict(min_leaf=32, purity_limit=.93, max_depth=10, max_iter=15)


def encode(x,tr,names):
    z,q,kept,params=[],[],[],{}
    for name,col in zip(names,x):
        a=col[tr]
        v=a[np.isfinite(a)]
        if not len(v) or v.min()==v.max(): continue
        if name in CATS:
            # Temporary file dictionary IDs only identify tokens; rebuild compact train-only codes.
            counts=np.bincount(v.astype(int))
            known=np.flatnonzero(counts)
            vocab=np.full(max(len(counts),int(np.nanmax(col))+1),-1,dtype=np.int32)
            vocab[known]=np.arange(len(known))
            fill=int(counts.argmax())
            values=vocab[np.where(np.isfinite(col),col,fill).astype(int)]
            code=values[tr]
            scaled=values/(len(known)-1)
            params[name]=dict(kind='categorical',n=len(known),unknown=int((values<0).sum()))
        else:
            lo,hi,med=v.min(),v.max(),np.median(v)
            values=np.where(np.isfinite(col),col,med)
            scaled=(values-lo)/(hi-lo)
            code=global_bins(values[tr,None]).ravel()
            if not np.ptp(code):
                code=(values[tr]>lo).astype(int)
            params[name]=dict(kind='numeric',median=float(med),min=float(lo),max=float(hi))
        assert 0<=code.min() and code.max()<255 and np.isfinite(scaled).all()
        z.append(scaled.astype(np.float32));q.append(code.astype(np.uint8));kept.append(name)
    return np.stack(z),np.stack(q),kept,params


def score(q,y,group,controls,selected,lib):
    n=len(y)
    assert q.flags.c_contiguous and q.dtype==np.uint8 and q.shape[1]==n
    y=np.ascontiguousarray(y,np.int32)
    out=np.full(len(q),np.inf)
    out[selected]=-np.inf
    radix=q.max(1).astype(np.int32)+1
    for code in controls:
        g=group if code is None else group*(int(code.max())+1)+code
        g=np.ascontiguousarray(pd.factorize(g)[0],np.int32)
        assert g.min()>=0 and len(g)==n
        lib.gains(n,len(q),int(y.max()+1),int(g.max()+1),
                  *(ctypes.c_void_p(v.ctypes.data) for v in (g,y,q,radix,out)))
    return out


def rank(q, y, mode, limit, lib):
    """Rank by MI or incremental CMIM, preserving the original field tie order."""
    if mode not in ("MI", "CMIM"):
        raise ValueError(mode)
    order, trace = [], []
    group = np.zeros(len(y), dtype=np.int64)
    values = score(q, y, group, [None], order, lib)
    for step in range(limit):
        if step and mode == "CMIM":
            gains = score(q, y, group, [q[order[-1]]], order, lib)
            values = np.minimum(values, gains)
        values[order] = -np.inf
        ties = np.flatnonzero(values >= values.max() - 1e-10)
        order.append(int(ties[0]))
        trace.append([1, float(values.max()), len(ties)])
    return order, trace
