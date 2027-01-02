"""Evaluate frozen choices. Rank intervention regions using training labels only."""
import ast
import json
import os
from pathlib import Path
import sys
import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score, matthews_corrcoef
from .cohort import OUT, file_hash
from .evaluation import write, DEPTHS
from .reliable_run import jobs, get_data, reference, test_codes, source
from .reliability import contributions


def macro(cm):
    return float(np.mean(2*cm.diagonal()/(cm.sum(0)+cm.sum(1))))


def matched_pairs(g,values,weights,rng):
    """Maximal disjoint unequal-value swaps within each ball, high/low vs random."""
    order = np.lexsort((rng.random(len(g)),values,g))
    parts = np.split(order,np.flatnonzero(np.diff(g[order]))+1)
    pool = []
    for a in parts:
        if len(a)<2:
            continue
        m = min(len(a)//2,len(a)-np.unique(values[a],return_counts=True)[1].max())
        if m:
            pairs = np.stack([a[:m],a[-m:]],axis=1)
            assert np.all(values[pairs[:,0]]!=values[pairs[:,1]])
            pool.append((weights[g[a[0]]],pairs))
    if len(pool)<2:
        return None
    pool.sort(key=lambda p:p[0])
    if pool[-1][0]<=pool[0][0]+1e-12:
        return None
    # Keep ties on one side of the median boundary.
    cuts = [i for i in range(1,len(pool)) if pool[i][0]>pool[i-1][0]+1e-12]
    if not cuts:
        return None
    n = min(cuts,key=lambda i:abs(2*i-len(pool)))
    lo = np.concatenate([v for _,v in pool[:n]])
    hi = np.concatenate([v for _,v in pool[n:]])
    allpairs = np.concatenate([v for _,v in pool])
    size = min(len(lo),len(hi),len(g)//20,2500)
    if size<16:
        return None
    return [a[rng.choice(len(a),size,replace=False)] for a in (hi,lo,allpairs)]


def explain(item,route,code,y,model,test,col,pred,cm,seed):
    m = item['balls']
    w = np.array(item['weights'])
    # Reserve bin zero for unseen held-out values.
    testbits = contributions(route,code.astype(int)+1,y,m)
    n = np.bincount(route,minlength=m)
    top = int(w.argmax())
    info = dict(top=top,top_train=int(item['support'][top]),top_test=int(n[top]),
                test_counts=n.tolist(),test_bits=testbits.tolist(),empty=int(sum(n==0)),
                tv=None,recovered=None,matched_rows=0,loss=[])
    if w.sum()<=1e-10 or testbits.sum()<=1e-10 or m==1:
        return info
    info.update(tv=float(.5*abs(w/w.sum()-testbits/testbits.sum()).sum()),
                recovered=bool(testbits[top]>=testbits.max()-1e-10))
    for rep in range(5):
        pools = matched_pairs(route,test[:,col],w,np.random.default_rng(seed+rep))
        if pools is None:
            break
        ids = np.stack(pools)
        src = ids.ravel()
        changed = test[src].copy()
        changed[:,col] = test[ids[:,:,::-1].ravel(),col]
        assert np.all(changed[:,col]!=test[src,col])
        alt = model.predict(changed).reshape(3,-1)
        info['matched_rows'] = alt.shape[1]
        losses = []
        for rows,p in zip(ids.reshape(3,-1),alt):
            def sub(guess):
                return np.bincount(y[rows]*len(cm)+guess,minlength=cm.size).reshape(cm.shape)
            losses.append(100*(macro(cm)-macro(cm-sub(pred[rows])+sub(p))))
        info['loss'].append(losses)
    return info


def fit(a,y,tr,va,te,s,dest,cols,prior):
    scores = []
    best = -1.
    depths = DEPTHS if not prior else [int(float(prior['depth'])) if prior['depth'] else None]
    for depth in depths:
        clf = RandomForestClassifier(n_estimators=64,random_state=s,max_depth=depth,
                 class_weight='balanced',n_jobs=1).fit(a[tr],y[tr])
        value = float(f1_score(y[va],clf.predict(a[va]),average='macro'))
        scores.append(value)
        if value>best:
            best,model,chosen = value,clf,depth
    if prior:
        assert abs(best-float(prior['macro_f1_val']))<1e-10
        scores = ast.literal_eval(prior['validation'])
    lock = dict(cols=cols,depth=chosen,validation=scores,val=best,prior=bool(prior))
    tag = '_'.join(map(str,cols))
    write(dest/f'lock_{tag}.json',lock)
    test = a[te]
    pred = model.predict(test)
    cm = confusion_matrix(y[te],pred)
    if prior:
        assert np.array_equal(cm,ast.literal_eval(prior['cm']))
    lock.update(f1=macro(cm),cm=cm.tolist(),accuracy=float((pred==y[te]).mean()),
                mcc=float(matthews_corrcoef(y[te],pred)),
                balanced=float(np.mean(cm.diagonal()/cm.sum(1))))
    return lock,model,test,pred,cm


def evaluate(root,ds,s,task):
    name = f'{ds}_{s}_{task}'
    dest = OUT/name
    dest.mkdir()
    summary = json.loads((root/name/'locked.json').read_text())
    assert summary['split']==file_hash(source(ds)/f'{s}.npy')
    tr,va,te,y,z,q,names,params = get_data(ds,s,task)
    assert names==summary['names']
    codes = test_codes(ds,tr,te,q,names,params)
    old = reference(ds,s,task)
    routes = np.load(root/name/'routes.npz')
    assert np.array_equal(routes['row'],te)
    prior = {tuple(ast.literal_eval(r['columns'])):r for r in old.values()}
    sets = {}
    for item in summary['plan']:
        sets.setdefault(tuple(item['cols']),[]).append(item)
    for cols,items in sets.items():
        ref = prior.get(cols)
        if ref and len(cols)!=5:
            record = dict(f1=float(ref['macro_f1']),cm=ast.literal_eval(ref['cm']),
                          accuracy=float(ref['accuracy']),mcc=float(ref['mcc']),
                          balanced=float(ref['balanced_accuracy']),val=float(ref['macro_f1_val']),
                          validation=ast.literal_eval(ref['validation']),prior=True,cols=list(cols),
                          depth=int(float(ref['depth'])) if ref['depth'] else None)
        else:
            record,model,test,pred,cm = fit(z[list(cols)].T,y,tr,va,te,s,dest,list(cols),ref)
        for item in items:
            method,k = item['method'], item['k']
            out = dict(ds=ds,seed=s,task=task,k=k,method=method,fields=item['fields'],**record)
            if k==5:
                out['explain'] = explain(item,routes[item['stage']],codes[item['j']],y[te],
                                         model,test,cols.index(item['j']),pred,cm,s*10)
            if method=='P1':
                assert abs(record['f1']-float(old['P1-BIC',k]['macro_f1']))<1e-10
            write(dest/f'{method}_{k}.json',out)
            print(name,k,method,round(record['f1'],5),flush=True)
    assert len(summary['plan'])==13
    write(dest/'done.json',dict(rows=len(summary['plan'])))


if __name__=='__main__':
    root = Path(sys.argv[1])
    seal = json.loads((root/'sealed.json').read_text())
    assert len(seal)==2*len(jobs())
    for path,digest in seal.items():
        assert file_hash(root/path)==digest
    write(OUT/'protocol.json',dict(selection=str(root),seal=file_hash(root/'sealed.json'),
          sources={p.name:file_hash(p) for p in Path(__file__).parent.glob('*.py')}))
    Parallel(n_jobs=int(os.getenv('IFFS_JOBS','8')),batch_size=1)(
        delayed(evaluate)(root,*job) for job in jobs())
    write(OUT/'done.json',dict(rows=13*len(jobs())))
