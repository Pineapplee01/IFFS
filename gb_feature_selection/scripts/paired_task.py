"""Five-field crossover, frozen RF protocol and two-factor minority checks."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys,json,os
import numpy as np
from gbfs.holdout.ranking import encode,OPTIONS
from gbfs.holdout.forward import forward
from gbfs.holdout.reliable_eval import fit
from gbfs.holdout.cohort import SEEDS
from gbfs.balls import BallTree

def rebuild(q,y):
    a=np.ascontiguousarray(q.T,dtype=float)
    a/=np.maximum(1,a.max(0))
    return BallTree(**dict(OPTIONS,purity_mode='bic')).fit(a,y).predict(a)

def save(p,x):
    with p.open('x') as f:json.dump(x,f,allow_nan=False)
def read(p):return json.loads(p.read_text())

def trial(d,s,cohort,root):
    meta,data,y,g,splits=cohort
    out=root/f'{d}_{s}'
    out.mkdir()
    tr,va,te=[np.flatnonzero(splits[s]==i) for i in range(3)]
    z,q,names,_=encode(data,tr,meta['names'])
    q=np.ascontiguousarray(q)
    b=(y!=0).astype(np.int64)
    prev=Path('verified/forward_Z8MWiwBX/runs/forward_20270102_002537_2552211')/f'{d}_{s}_NoBIC_multiclass'
    old=read(prev/'path.json')
    assert old['split']==meta['splits'][str(s)]['sha256']
    def choose(spec):
        name,labels,cb,rel=spec
        cols,steps=forward(q,labels[tr],names,g[tr],s,'NoBIC',5,lambda:{},rebuild,class_balance=cb,reliability=rel)
        assert len(cols)==5
        if name=='M':
            assert cols==old['cols']
            assert all(np.isclose(a['score'],p['score'],atol=1e-8) for a,p in zip(steps,old['steps']))
        save(out/(name+'.json'),dict(cols=cols,fields=[names[i] for i in cols],steps=steps))
        return name,tuple(sorted(cols))
    with ThreadPoolExecutor(3) as pool:
        choices=dict(pool.map(choose,[('B',b,True,True),('M',y,True,True),('unweighted',y,False,True),
                                      ('unchecked',y,True,False),('raw',y,False,False)]))
    using={}
    for name,cols in choices.items():
        for task in ('B','M') if name in ('B','M') else ('M',):
            using.setdefault((task,cols),[]).append(name)
    save(out/'frozen.json',dict(seed=s,ds=d,split=old['split'],choices=choices,names=names))
    print(d,s,'locked',len(using),flush=True)
    def evaluate(item):
        (task,cols),methods=item
        dest=out/(task+'_'+'_'.join(methods))
        dest.mkdir()
        r,model,test,pred,cm=fit(z[list(cols)].T,b if task=='B' else y,tr,va,te,s,dest,list(cols),None)
        if task=='B':
            r['detected']=np.bincount(y[te],weights=pred,minlength=len(meta['labels'])).astype(int).tolist()
        if task=='M' and 'M' in methods:
            prev_r=read(prev/'k5.json')
            r['exact_replay']=prev_r['cm']==r['cm'] and np.allclose(prev_r['validation'],r['validation'])
        save(dest/'result.json',dict(task=task,methods=methods,**r))
        return dest.name
    with ThreadPoolExecutor(4) as pool:
        save(out/'done.json',list(pool.map(evaluate,using.items())))
    print(d,s,'done',flush=True)
def main():
    root=Path(sys.argv[1])
    root.mkdir()
    for d in sys.argv[2:]:
        if 'IFFS_REGISTRIES' in os.environ:
            from gbfs.holdout.reliable_run import verify,source
            p=source(d)
            cohort=(verify(d),np.load(p/'data.npy',mmap_mode='r'),np.load(p/'y.npy'),np.load(p/'groups.npy'),
                    {s:np.load(p/f'{s}.npy') for s in SEEDS})
        else:
            from scripts.paired_cohort import load
            cohort=load(d)
        for s in SEEDS:trial(d,s,cohort,root)
        del cohort
if __name__=='__main__':main()
