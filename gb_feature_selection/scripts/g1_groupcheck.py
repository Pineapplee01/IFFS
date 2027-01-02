"""Unplanned, paired weighting sensitivity for the three X k=5 switches at 10%."""
from pathlib import Path
import argparse
import itertools
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from joblib import Parallel,delayed
from scripts.g1_generation import c,read,sha,save


def metric(cm):
    y=cm.astype(float)
    return float(np.mean(2*y.diagonal()/(y.sum(0)+y.sum(1))))


def replay(root,cfg,s):
    ds='X'
    source=Path(cfg['source'])
    key=f"{s['seed']}_{s['fold']}"
    path=Path(ds)/key/'10'
    tr,test,_,_,_=c.resolve(source,ds,key,10)
    rx=root/path
    assert sha(rx/'choices.json')==read(root/'frozen.json')[path.as_posix()]
    case=read(rx/'choices.json')['cases']['5']
    ref=read(source/ds/'registry.json')
    y=np.load(source/ds/'y.npy',mmap_mode='r')
    g=np.load(source/ds/'groups.npy',mmap_mode='r')[test]
    ids,inverse,n=np.unique(g,return_inverse=True,return_counts=True)
    weights=1./n[inverse.ravel()]
    assert np.allclose(np.bincount(inverse.ravel(),weights),1)
    all_values=np.load(c.P1/path/'z.npy',mmap_mode='r')
    labels=cfg['data'][ds]['labels']
    src,dst=labels.index('RDOS'),labels.index('Discovering_resources')
    assert set(y[test])==set(range(len(labels)))
    metrics={}
    by={}
    for m in ('GB','G1'):
        tag=c.field_tag(ref['names'],case,m)
        ref_model=read(rx/'eval'/(tag+'.json'))
        z=all_values[ref_model['cols']].T.copy()
        model=RandomForestClassifier(n_estimators=64,class_weight='balanced',n_jobs=1,random_state=s['seed'])
        model.fit(z[:len(tr)],y[tr])
        pred=by[m]=model.predict(z[len(tr):])
        ordinary=confusion_matrix(y[test],pred,labels=np.arange(len(labels)))
        weighted=confusion_matrix(y[test],pred,labels=np.arange(len(labels)),sample_weight=weights)
        assert np.array_equal(ordinary,ref_model['cm']) and abs(weighted.sum()-len(ids))<1e-5
        metrics[m]=dict(tag=tag,weighted=weighted.tolist(),normal=metric(ordinary),balanced=metric(weighted))
    mask=(y[test]==src)&(by['G1']==dst)&(by['GB']!=dst)
    assert int(mask.sum())==s['added']
    seen,cnt=np.unique(g[mask],return_counts=True)
    gid=seen[int(cnt.argmax())]
    biggest=(g==gid)
    result=dict(seed=s['seed'],fold=s['fold'],n=len(test),groups=len(ids),added=int(mask.sum()),
                largest_added=int((mask&biggest).sum()),group_n=int(biggest.sum()),
                group_source=int((biggest&(y[test]==src)).sum()),metrics=metrics)
    for m in ('GB','G1'):
        result[m+'_pair']=int((biggest&(y[test]==src)&(by[m]==dst)).sum())
    for name in ('normal','balanced'):
        result[name+'_delta']=100*(metrics['G1'][name]-metrics['GB'][name])
    return result,gid


def run(root):
    dest=root/'group_sensitivity.json'
    assert not dest.exists()
    cfg=read(root/'config.json')
    check=read(root/'x_switch.json')
    assert sha(root/'derived.json.gz')==check['source']
    samples=Parallel(n_jobs=3)(delayed(replay)(root,cfg,s) for s in check['switched'])
    same=[dict(a=a['seed'],b=b['seed'],same=bool(i==j)) for (a,i),(b,j) in itertools.combinations(samples,2)]
    count=0
    for base,h in read(root/'frozen.json').items():
        if base.startswith('X/') and base.endswith('/10'):
            file=root/base/'choices.json'
            assert sha(file)==h
            record=read(file)['cases']['5']
            if record['methods']['GB']['field']==record['methods']['G1']['field']:
                count+=1
    assert count==12
    rows=[x for x,_ in samples]
    means={name:sum(a[name+'_delta'] for a in rows)/(count+len(rows)) for name in ('normal','balanced')}
    save(dest,dict(script=sha(Path(__file__)),input=sha(root/'x_switch.json'),same=count,means=means,
                   same_largest=same,cases=rows))
    print('Group weighting',means,same,sha(dest),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    args=parser.parse_args()
    if not __debug__:
        parser.error('assertions required')
    run(args.root)

