"""Full natural-subset comparisons on the locked five-seed registry."""
import os,json,hashlib,time,ctypes,sys
from pathlib import Path
from joblib import Parallel,delayed
import numpy as np
import pandas as pd
from scripts.safe_registry import SEEDS,OUT,file_hash
from scripts.safe_rank import rank,encode
from scripts.full_methods import sfs,evaluate
from scripts.full_nrs import reduce_nrs
BASE=Path('runs/full3_20261231_001413_1277185')
SEEDLIST=SEEDS
def hypergraph(A,y):
    text=Path('runs/fullref_src/GBDH.txt').read_text()
    assert hashlib.sha256(text.encode()).hexdigest()=='dc03fd531e608a31aef7f8fe4e1fcdbe3cad591d7c05be48e77b24072769be45'
    ns={}
    exec(compile(text.split('def train_and_evaluate')[0].replace('from matplotlib import pyplot as plt',''),'GBDH-FS.ipynb','exec'),ns)
    d=A.shape[1]
    data=np.column_stack([A,y,np.arange(len(A))])
    attrs=ns['global_attr_index']=ns['re_attr'](data[:,:-1])
    balls=ns['GBList'](data,list(range(d)),attrs)
    minimum=int(np.ceil(.01*len(y)))
    balls.init_granular_balls(purity=1,min_sample=minimum)
    labels=np.array([b.label for b in balls.granular_balls])
    centers=balls.get_center()
    sizes=np.array(balls.get_data_size())
    assert sizes.sum()==len(y)
    diff=ns['Faia_vectorized'](centers,attrs,.5)
    cut=ns['lamadax_fun'](diff,ns['Fai'](diff),labels)
    weights,_=ns['w_e'](diff,cut,labels,sizes)
    selected,remaining=ns['reduct2'](weights,d+1)
    return list(map(int,selected)),dict(min_sample=minimum,balls=len(labels),edges=len(weights),remaining=remaining)

def context(ds,seed,fold):
    key=f'{seed}_{fold}'
    p=BASE/ds
    report=BASE/'report'
    splits=pd.read_csv(report/'splits.csv')
    sha=file_hash(p/(key+'.npy'))
    assert set(splits[(splits.ds==ds)&(splits.seed==seed)&(splits.fold==fold)].sha256)=={sha}
    split=np.load(p/(key+'.npy'))
    tr,te=np.flatnonzero(split!=2),np.flatnonzero(split==2)
    y,g=[np.load(p/(v+'.npy')) for v in ('y','groups')]
    assert not np.intersect1d(g[tr],g[te]).size
    assert len(y)==(820834 if ds=='X' else 157800)
    ref=json.loads((p/f'{key}_ranks.json').read_text())['refit']
    z=np.load(p/f'{key}_refit.npy',mmap_mode='r')
    assert z.shape==(len(ref['names']),len(y))
    return key,p,sha,tr,te,y,ref,z

def save(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,allow_nan=False,default=lambda v:v.item()))
    tmp.replace(path)

def trial(ds,seed,fold,method):
    dest=OUT/f'{ds}_{seed}_{fold}_{method}.json'
    if dest.exists():return
    key,p,sha,tr,te,y,r,z=context(ds,seed,fold)
    names=r['names']
    np.random.seed(seed)
    A=z[:,tr].T.copy()
    yt=y[tr]
    t=time.perf_counter()
    cols,trace={'GBNRS':reduce_nrs,'SFS':sfs,'GBDH':hypergraph}[method](A,yt)
    seconds=time.perf_counter()-t
    del A
    assert cols and len(set(cols))==len(cols)
    result=dict(ds=ds,seed=seed,fold=fold,method=method,sha=sha,seconds=seconds,names=names,
                k=len(cols),fields=[names[i] for i in cols],trace=trace,
                **evaluate(z,cols,tr,te,y,seed))
    save(dest,result)
    print('DONE',dest.name,len(cols),round(seconds,2),flush=True)

def jobs():
    return [(ds,s,f) for s in SEEDLIST for f in [1,2,3] for ds in ['X','Edge']]

if __name__=='__main__':
    assert OUT!=Path('runs/full3')
    tasks=[(ds,s,f,m) for m in sys.argv[1:] for ds,s,f in jobs()]
    Parallel(n_jobs=int(os.getenv('IFFS_JOBS','24')),batch_size=1)(
        delayed(trial)(*args) for args in tasks)
