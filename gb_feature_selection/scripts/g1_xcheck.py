"""Post-hoc diagnosis only: replay X 10% fifth-field switches with frozen models."""
import argparse
import itertools
from pathlib import Path
import numpy as np
from joblib import Parallel,delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from scripts.g1_generation import c,read,sha,save


def coverage(x,y,a,b,eval_rows):
    """For the affected outer rows, count exact representation matches in training."""
    if not len(eval_rows):
        return {}
    arr=np.ascontiguousarray(x)
    arr[arr==0]=0
    assert np.isfinite(arr).all()
    key=arr.view(np.dtype((np.void,arr.dtype.itemsize*arr.shape[1]))).ravel()
    _,cnt=np.unique(key[eval_rows],return_counts=True)
    both=np.isin(key[eval_rows],key[:len(y)][y==a])
    clash=np.isin(key[eval_rows],key[:len(y)][y==b])
    return dict(n=len(eval_rows),distinct=len(cnt),largest=int(cnt.max()),
                same=int(both.sum()),other=int(clash.sum()),other_only=int((clash&~both).sum()))


def replay(root,cfg,folder):
    d=root/folder
    r=read(d/'choices.json')
    case=r['cases']['5']
    src=Path(cfg['source'])
    key=f"{r['seed']}_{r['fold']}"
    tr,te,_,_,_=c.resolve(src,'X',key,10)
    assert r['ds']=='X' and r['p']==10
    label=cfg['data']['X']['labels']
    y=np.load(src/'X/y.npy',mmap_mode='r')
    groups=np.load(src/'X/groups.npy',mmap_mode='r')
    z=np.load(c.P1/folder/'z.npy',mmap_mode='r')
    assert z.shape[1]==len(tr)+len(te)
    qa=np.load(c.P1/folder/'q.npy',mmap_mode='r')
    sv=np.load(c.P1/folder/'testq.npy',mmap_mode='r')
    original=read(src/'X/registry.json')['names']
    a,b=label.index('RDOS'),label.index('Discovering_resources')
    pred={}
    cols={}
    for method in ('GB','G1'):
        tag=c.field_tag(original,case,method)
        locked=read(d/'eval'/(tag+'.json'))
        cols[method]=locked['cols']
        values=z[locked['cols']].T.copy()
        clf=RandomForestClassifier(n_estimators=64,n_jobs=1,class_weight='balanced',random_state=r['seed'])
        clf.fit(values[:len(tr)],y[tr])
        guess=clf.predict(values[len(tr):])
        assert np.array_equal(confusion_matrix(y[te],guess,labels=np.arange(len(label))),locked['cm'])
        pred[method]=guess
    is_src=y[te]==a
    was=is_src&(pred['GB']==b)
    now=is_src&(pred['G1']==b)
    added=now&~was
    affected=np.flatnonzero(added)
    rows=te[affected]
    _,co=np.unique(groups[rows],return_counts=True)
    summary=dict(seed=r['seed'],fold=r['fold'],old=case['methods']['GB']['field'],new=case['methods']['G1']['field'],
              total=int(is_src.sum()),old_errors=int(was.sum()),new_errors=int(now.sum()),added=len(rows),
              fixed=int((was&~now).sum()),formerly_correct=int(np.sum(pred['GB'][added]==a)),
              groups=len(co),largest_group=int(co.max()) if len(co) else 0,
              top10_groups=int(np.sort(co)[-10:].sum()),coverage={})
    cols['prefix']=[r['names'].index(q) for q in case['prefix']]
    for name,L in cols.items():
        # Ordinal Q and actual RF values are examined separately.
        for kind,x in [('rf',z[L].T.copy()),('q',np.column_stack([qa[L],sv[L]]).T.copy())]:
            summary['coverage'][name+'_'+kind]=coverage(x,y[tr],a,b,len(tr)+affected)
    print('verified',folder,len(rows),flush=True)
    return summary,rows,groups[rows]


def run(root):
    dest=root/'x_switch.json'
    assert not dest.exists()
    cfg=read(root/'config.json')
    frozen=read(root/'frozen.json')
    sel=[]
    for k,v in frozen.items():
        if k.startswith('X/') and k.endswith('/10'):
            assert sha(root/k/'choices.json')==v
            methods=read(root/k/'choices.json')['cases']['5']['methods']
            if methods['GB']['field']!=methods['G1']['field']:
                sel.append(k)
    assert len(sel)==3
    full=Parallel(n_jobs=3)(delayed(replay)(root,cfg,name) for name in sorted(sel))
    overlap=[]
    for (a,ix,g),(b,iy,h) in itertools.combinations(full,2):
        overlap.append(dict(seed1=a['seed'],seed2=b['seed'],records=len(np.intersect1d(ix,iy)),
                            groups=len(np.intersect1d(g,h)),union=len(np.union1d(ix,iy))))
    out=dict(script=sha(Path(__file__)),frozen=sha(root/'frozen.json'),
             source=sha(root/'derived.json.gz'),switched=[x[0] for x in full],overlap=overlap)
    save(dest,out)
    print('Completed switch replay',sha(dest),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    args=ap.parse_args()
    if not __debug__:
        ap.error('assertions required')
    run(args.root)

