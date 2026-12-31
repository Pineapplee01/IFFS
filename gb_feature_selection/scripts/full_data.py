"""Build raw full-data folds on a100. No downsampling or row exclusion."""
from pathlib import Path
import json
import os
import numpy as np
import pandas as pd
import sklearn
from data_io import file_hash
from scripts.industrial_cv3 import COLS, XC, SEED, folds
from scripts.xiiotid_smoke import numeric_fields

ROOT = Path('../datasets')
OUT = Path(os.environ.get('IFFS_OUT','runs/full3'))
SOURCES = {
    'Edge': ('edge.csv',157800,15,'53101fad091af20bee815860962a5016b802ee45d456a141042f6183094c3c1a'),
    'X': ('X-IIoTID dataset.csv',820834,19,'7b9290057ee42e784da3c0d84b781815502c9205c74175c96374e71a5ffd98a0')}


def prepare(name):
    fname,n,c,digest = SOURCES[name]
    file = ROOT/fname
    assert file_hash(file)==digest
    if name=='X':
        names = list(XC)
        d = pd.read_csv(file,usecols=names+['class1'],dtype=str)
        target = d.class1.str.strip()
        numeric_fields(d)
        groups = pd.util.hash_pandas_object(d[names],index=False).to_numpy()
        info = dict(grouping='numeric feature vector before imputation')
    else:
        names = list(COLS)
        d = pd.read_csv(file,dtype=str,keep_default_na=False)
        target = d.Attack_type.str.strip()
        # The raw metadata columns are proxies only, including on malformed rows.
        a = d['ip.src_host']+':'+d['tcp.srcport']
        b = d['ip.dst_host']+':'+d['tcp.dstport']
        groups = np.where(a<=b,a+'|'+b,b+'|'+a)
        bad = ~d['frame.time'].str.strip().str.startswith('2021 ')
        info = dict(grouping='unordered raw endpoint and TCP port pairs',
                    unusual_time_rows=int(bad.sum()),unusual_by_label=target[bad].value_counts().to_dict())
        d[names] = d[names].apply(pd.to_numeric,errors='coerce')
    assert len(d)==n and target.nunique()==c and not target.isna().any()
    labels = ['Normal']+sorted(set(target)-{'Normal'})
    y = pd.Categorical(target,categories=labels).codes.astype('int64')
    x = d[names].to_numpy(float)
    x[~np.isfinite(x)] = np.nan
    g = pd.factorize(groups,sort=True)[0]
    folder = OUT/name
    folder.mkdir(parents=True,exist_ok=False)
    card = dict(rows=len(y),sha256=digest,fields=names,labels=labels,counts=np.bincount(y).tolist(),
                missing=np.isnan(x).sum(axis=0).tolist(),groups=int(g.max()+1),seed=SEED,
                sklearn=sklearn.__version__,numpy=np.__version__,pandas=pd.__version__,**info)
    print(name,card,flush=True)
    fold = np.zeros(n,dtype=np.int8)
    for i,(tr,te) in enumerate(folds(x,y,g),1):
        fold[te]=i
        print(name,i,len(te),np.bincount(y[te]),flush=True)
    for k,v in dict(x=x,y=y,g=g,fold=fold).items():
        np.save(folder/(k+'.npy'),v)
    (folder/'card.json').write_text(json.dumps(card,indent=2))


if __name__=='__main__':
    for name in SOURCES:
        prepare(name)
