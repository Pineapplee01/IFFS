"""Identical four-field context as an extra fifth-choice intervention, plus full paths."""
import os,sys,time,resource
from multiprocessing import get_context
from scripts.hierarchy_eval import fit,cohort,encode,np,read,save,Path,SEEDS,budgets
from gbfs.holdout.partitions import METHODS,DecisionTreeClassifier,choose,halves,repair,flat,geometry
root=Path(os.environ['IFFS_OUT'])
src=Path(sys.argv[1])
registry=Path(os.environ['IFFS_REGISTRIES'])
old=registry/'norm_Oqp6OKNL/gb_feature_selection/runs/hierarchy_20270102_142703_3428672'
forwarddir=registry/'forward_Z8MWiwBX/gb_feature_selection/runs'
records={}
def intervention(job):
    s,t=job
    z,q,parts,names=records[s]
    tr=parts[0]
    yt=(y if t=='M' else binary)[tr]
    code=halves(g[tr],71000+s)*(int(yt.max())+1)+yt
    ref=read(src/f'{d}_{s}_{t}_GB.json')
    ix=ref['cols'][:4]
    a=ref['steps'][3]
    target=a['balls']
    x=np.ascontiguousarray(q[ix].T,dtype=float)
    x/=np.maximum(x.max(0),1)
    data={}
    for mode in ('Random','CART','KMeans','Global'):
        rng=np.random.default_rng(s+7013*4)
        if mode=='Global' or target==1:ids=np.zeros(len(tr),dtype=np.int64)
        elif mode=='Random':ids=rng.permutation(np.repeat(np.arange(target),a['sizes']))
        else:
            if mode=='KMeans':ids=flat(x,target,rng)
            else:ids=DecisionTreeClassifier(criterion='entropy',min_samples_leaf=32,max_leaf_nodes=target,random_state=s).fit(x,yt).apply(x)
            ids,_,_=repair(x,ids,target)
        assert np.bincount(ids).min()>=32
        j,_,scores,_,_=choose(q,yt,names,code,ix,ids,False)
        data[mode]=dict(cols=ix+[j],scores=scores,target=target,balls=int(ids.max()+1),**geometry(x,ids,yt))
    save(root/f'{d}_{s}_{t}_context.json',data)
    return s,t
def prepare(s):
    stem=f'{d}_{s}'
    z,q,parts,names=records[s]
    out=root/stem
    out.mkdir()
    plan=read(old/stem/'plan.json')
    assert names==plan['names'] and meta['splits'][str(s)]['sha256']==plan['split']
    items={}
    def add(t,m,ix):
        cols=sorted(ix)
        key=t+'_'+'_'.join(map(str,cols))
        if key not in items:
            r=items[key]=dict(target=t,cols=cols,uses=[])
            if key in plan['items']:
                prev=plan['items'][key]
                assert prev['cols']==cols and prev['target']==t
                r['cache']=prev['cache'] if 'cache' in prev else read(old/stem/key/'result.json')
                r['origin']='norm'
            elif t=='M':
                p=forwarddir/'forward_20270102_001734_2528242'/(stem+key[1:])/'result.json'
                if p.exists():
                    prev=read(p)
                    assert prev['cols']==cols and prev['seed']==s and prev['ds']==d
                    r['cache']=prev
                    r['origin']='forward'
        items[key]['uses'].append((m,ix))
    for t in 'BM':
        for mode in METHODS:
            a=read(src/f'{stem}_{t}_{mode}.json')
            assert a['names']==names and a['split']==plan['split']
            if t=='M' and mode=='Local':
                check=read(forwarddir/'forward_20270102_001702_2526345'/(stem+'_NoBIC.json'))
                assert check['cols']==a['cols'] and check['split']==a['split']
            for k in budgets:
                if len(a['cols'])>=k:add(t,mode,a['cols'][:k])
        for mode,row in read(root/f'{stem}_{t}_context.json').items():
            add(t,'Context-'+mode,row['cols'])
    save(out/'plan.json',dict(ds=d,seed=s,names=names,split=plan['split'],items=items))
    plans[s]=items
def evaluate(job):
    s,key=job
    z,_,parts,_=records[s]
    r=plans[s][key]
    p=root/f'{d}_{s}'/key
    p.mkdir()
    start=time.perf_counter()
    fit(z[r['cols']].T,y if r['target']=='M' else binary,*parts,s,p)
    save(p/'cost.json',dict(seconds=time.perf_counter()-start,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
    return s,key
if __name__=='__main__':
    for d in ('X','Edge'):
        while not (src/(d+'.done')).exists():time.sleep(5)
        meta,x,y,g,splits=cohort(d)
        binary=(y>0).astype(int)
        plans={}
        for s in SEEDS:
            parts=[np.flatnonzero(splits[s]==i) for i in range(3)]
            z,q,names,_=encode(x,parts[0],meta['names'])
            records[s]=(z,np.ascontiguousarray(q),parts,names)
        with get_context('fork').Pool(8,maxtasksperchild=1) as pool:
            print('context',d,pool.map(intervention,[(s,t) for s in SEEDS for t in 'BM']),flush=True)
        for s in SEEDS:prepare(s)
        jobs=[(s,key) for s in SEEDS for key,r in plans[s].items() if 'cache' not in r]
        jobs.sort(key=lambda a:(5,8,12,2,3).index(len(plans[a[0]][a[1]]['cols'])))
        print(d,'new fits',len(jobs),'cached',sum(map(len,plans.values()))-len(jobs),flush=True)
        with get_context('fork').Pool(24,maxtasksperchild=2) as pool:
            for i,r in enumerate(pool.imap_unordered(evaluate,jobs)):print(d,i+1,r,flush=True)
        save(root/(d+'.done'),True)
        records.clear()
