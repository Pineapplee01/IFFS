"""Matched field sets across binary, full multiclass and oracle attack-only tasks."""
import csv,sys,os,json,time,hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix,f1_score
from scripts.hierarchy_select import SEEDS,save,read,base,encode,budgets,cohort

def loadcsv(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def prepare(root,d,s):
    a=read(root/'paths'/f'{d}_{s}.json')
    names=a['names']
    choices={}
    cache={}
    def key(fields):return tuple(sorted(names.index(n) for n in fields.split(' | ')))
    def remember(t,ix,f,origin):
        if (t,ix) in cache: assert abs(cache[t,ix][0]-f)<1e-7,(t,ix,cache[t,ix],f)
        cache[t,ix]=(f,origin)
    for src in ['comparison_q3tI8D3T/runs','forward_Z8MWiwBX/seeds']:
        for r in loadcsv(Path('verified',src+'.csv')):
            if r['dataset']!=d or int(r['seed'])!=s or int(r['k']) not in budgets:continue
            assert r['split_sha']==a['split']
            if not r['fields']:continue
            t=r['task'][0].upper()
            m,k=r['method'],int(r['k'])
            ix=key(r['fields'])
            assert len(ix)==len(set(ix))==k
            f=float(r['f1'])*100 if 'f1' in r else float(r['macro_F1'])
            remember(t,ix,f,src)
            if t=='M' and (m in ['CMIM','mRMR'] or (k==5 and m in ['MI','JMI','RF','Stop','Rebuild','Full','Fisher','ReliefF'])):
                choices[m,k]=ix
            if t=='B' and k==5 and m=='CMIM':choices['CMIM-B',k]=ix
    for r in loadcsv(base/'runs.csv'):
        if r['dataset']==d and int(r['seed'])==s:
            assert r['split']==a['split']
            remember(r['target'],key(r['fields']),float(r['F1']),'paired_tasks_20270102')
    for m,p in a['paths'].items():
        for k in budgets:
            if k<=len(p['cols']) and (m!='B' or k==5):
                choices[m,k]=tuple(sorted(p['cols'][:k]))
    work=defaultdict(list)
    for (method,k),ix in choices.items():
        for t in ('BMT' if k==5 else 'BM'):
            work[t,ix].append(method)
    items=[]
    for (task,ix),methods in sorted(work.items(),key=lambda kv:((5,8,12,2,3).index(len(kv[0][1])),kv[0])):
        items.append(dict(target=task,cols=list(ix),methods=methods,cached=cache.get((task,ix))))
    return dict(ds=d,seed=s,names=names,split=a['split'],items=items)

def fit(a,y,tr,va,te,s,dest):
    scores=[]
    best=-1
    for depth in (20,None):
        model=RandomForestClassifier(n_estimators=64,random_state=s,max_depth=depth,
               class_weight='balanced',n_jobs=int(os.environ.get('IFFS_FIT_THREADS','6'))).fit(a[tr],y[tr])
        model.n_jobs=1
        value=float(f1_score(y[va],model.predict(a[va]),average='macro'))
        scores.append(value)
        if value>best:best,win,chosen=value,model,depth
    lock=dict(validation=scores,depth=chosen)
    save(dest/'lock.json',lock)
    pred=win.predict(a[te])
    cm=confusion_matrix(y[te],pred)
    save(dest/'result.json',dict(**lock,F1=float(f1_score(y[te],pred,average='macro'))*100,cm=cm.tolist()))

def evaluate(plan,data,out):
    meta,x,y,g,splits=data
    s=plan['seed']
    tr,va,te=idx=[np.flatnonzero(splits[s]==i) for i in range(3)]
    z,q,names,_=encode(x,tr,meta['names'])
    assert names==plan['names'] and meta['splits'][str(s)]['sha256']==plan['split']
    del q
    binary=(y>0).astype(np.int64)
    attack=[ix[y[ix]>0] for ix in idx]
    src={'B':(binary,idx),'M':(y,idx),'T':(y,attack)}
    # A literal re-fit, independent of cache, checks sorted input and threading.
    path=read(out.parent.parent/'paths'/f"{plan['ds']}_{s}.json")
    first=tuple(sorted(path['paths']['M']['cols'][:5]))
    control=out/'check'
    if not (control/'result.json').exists():
        control.mkdir()
        fit(z[list(first)].T,y,tr,va,te,s,control)
    prev=base/f"{plan['ds']}_{s}"
    prior,=[r for r in map(read,prev.glob('*/result.json')) if 'M' in r['methods'] and r['task']=='M']
    check=read(control/'result.json')
    assert check['cm']==prior['cm'] and np.allclose(check['validation'],prior['validation'])
    print(out.name,'control verified',flush=True)
    for i,item in enumerate(plan['items']):
        if item['cached']:continue
        p=out/str(i)
        if (p/'result.json').exists():continue
        p.mkdir()
        label,parts=src[item['target']]
        start=time.perf_counter()
        fit(z[item['cols']].T,label,*parts,s,p)
        print(out.name,i,item['target'],len(item['cols']),','.join(item['methods']),round(time.perf_counter()-start,1),flush=True)
    save(out/'done.json',True)

if __name__=='__main__':
    root=Path(sys.argv[1])
    plans=root/'evaluation'
    plans.mkdir(exist_ok=True)
    for d in sys.argv[2:]:
        while not (root/'paths'/(d+'.done')).exists():time.sleep(5)
        for s in SEEDS:
            dest=plans/f'{d}_{s}'
            plan=prepare(root,d,s)
            dest.mkdir(exist_ok=True)
            if not (dest/'plan.json').exists():save(dest/'plan.json',plan)
            assert read(dest/'plan.json')==json.loads(json.dumps(plan))
            print(d,s,'new',sum(not i['cached'] for i in plan['items']),flush=True)
        data=cohort(d)
        for s in SEEDS:
            dest=plans/f'{d}_{s}'
            if not (dest/'done.json').exists():evaluate(read(dest/'plan.json'),data,dest)
        del data
