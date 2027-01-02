"""Audit frozen artifacts only. Unpack both .tgz files in memory and recompute all metrics."""
from pathlib import Path
import json,tarfile,sys
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
P=Path('verified/partition_lpuTcdSu')
out=P/sys.argv[1]
out.mkdir()
def unpack(name):
    with tarfile.open(P/(name+'.tgz')) as z:
        return {e.name.removeprefix('./'):json.load(z.extractfile(e)) for e in z if e.isfile() and e.name.endswith('.json')}
def write(a,name):
    df=pd.DataFrame(a)
    df.to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig',float_format='%.10g')
    return df
meta={d:json.loads(Path('verified/holdout_20270101_212325',d+'.json').read_text()) for d in ('Edge','X')}
paths=unpack('paths')
strict=sys.argv[1]=='report'
if strict:
    extra=unpack('strict')
    changed={k:v for k,v in extra.items() if '/' not in k}
    assert len(changed)==8
    paths.update(changed)
budgets=[2,3,5,8,12]
rows=[];context=[];seeds=[];classes=[];fits=[]
for filename,a in sorted(paths.items()):
    d,t,s,m=a['ds'],a['task'],a['seed'],a['method']
    split=meta[d]['splits'][str(s)]
    assert split['sha256']==a['split'] and a['n']==split['sizes'][0] and split['cross_group_overlap']==0
    assert len(a['cols'])==len(a['steps'])==len(set(a['cols']))==12
    ref=paths[f'{d}_{s}_{t}_GB.json']
    prior=1
    scan=0;full=0;exact=True
    for k,(z,b) in enumerate(zip(a['steps'],ref['steps']),1):
        sizes=np.array(z['sizes'])
        cnt=np.array(z['counts'])
        assert len(sizes)==z['balls'] and sizes.min()>=32 and sum(sizes)==a['n']
        assert np.array_equal(cnt.sum(1),sizes)
        assert z['target']==b['balls'] and z['field']==a['names'][a['cols'][k-1]]
        assert len(z['scores'])==len(a['names'])-k+1 and z['scores'][z['field']]>=max(z['scores'].values())-1e-11
        if m=='Random':assert z['sizes']==b['sizes']
        if m=='Active':
            assert z['field']==b['field'] and z['counts']==b['counts']
            assert max(abs(v-b['scores'][f]) for f,v in z['scores'].items())<1e-9
        scan+=z['scanned']*len(z['scores']);full+=a['n']*len(z['scores'])
        now=z['balls']==b['balls']
        rows.append(dict(dataset=d,task=t,seed=s,method=m,k=k,field=z['field'],target=b['balls'],
            balls=len(sizes),same_count=now,matched_input=exact,min_size=sizes.min(),median_size=np.median(sizes),
            N=a['n'],purity=z['purity'],radius=z['radius'],overlap=z['overlap'],margin=z['margin'],
            separation=z['separation'],represented=z['covered_classes'],pure_mass=z['pure_mass'],
            merges=z['merges'],repair_splits=z['splits'],ties_split=z.get('tie_splits',0),seconds=z['seconds'],partition=z['partition'],
            scoring=z['seconds']-z['partition'],candidate_rows=scan,skipped=1-scan/full,parents=prior,active=z['live'],
            peak_MiB=a['peak'] if k==12 else None,diagnostic_s=a['diagnostic_s'] if k==12 else None))
        exact=exact and now
        prior=len(sizes)
geom=write(rows,'steps')
assert len(geom)==1920
print(geom.groupby('method').same_count.agg(['sum','size']).to_string())
metrics=['balls','min_size','median_size','purity','radius','overlap','margin','separation','represented','pure_mass',
         'seconds','partition','scoring','skipped','candidate_rows','peak_MiB','diagnostic_s','matched_input','same_count']
keys=['dataset','task','method','k']
write(geom[geom.k.isin(budgets)].groupby(keys)[metrics].mean().reset_index(),'geometry_cost')
if len(sys.argv)>2:sys.exit()
ev=unpack('evaluation')
if strict:
    assert geom[~geom.method.isin(['Local','Global'])].same_count.all()
    for key,a in extra.items():
        if not key.endswith('/plan.json'):continue
        base=ev[key]
        assert a['names']==base['names'] and a['split']==base['split']
        affected={(r['target'],m) for r in a['items'].values() for m,ix in r['uses']}
        for r in base['items'].values():
            r['uses']=[(m,ix) for m,ix in r['uses'] if (r['target'],m) not in affected]
        for tag,r in a['items'].items():
            if 'link' in r:base['items'][tag]['uses'].extend(r['uses'])
            else:
                assert tag not in base['items']
                base['items'][tag]=r
    ev.update({p:v for p,v in extra.items() if '/' in p and not p.endswith('/plan.json')})
for path,plan in sorted(ev.items()):
    if not path.endswith('plan.json'):continue
    d,s=plan['ds'],plan['seed']
    split=meta[d]['splits'][str(s)]
    assert split['sha256']==plan['split']
    for tag,item in plan['items'].items():
        t=item['target']
        p=path.split('/')[0]+'/'+tag+'/'
        fresh='cache' not in item
        if fresh:
            r=ev[p+'result.json']
            assert all(v==r[name] for name,v in ev[p+'lock.json'].items())
        else:r=item['cache']
        assert r['depth']==[20,None][np.argmax(r['validation'])]
        cm=np.asarray(r['cm'])
        tr=np.array(split['counts'][0]);te=np.array(split['counts'][2])
        labels=meta[d]['labels']
        if t=='B':
            tr,te=[np.array([v[0],sum(v[1:])]) for v in (tr,te)]
            labels=['Normal','Attack']
        assert np.array_equal(cm.sum(1),te)
        rare=(np.argsort(tr[1:],kind='stable')[:3]+1) if t=='M' else [int(tr.argmin())]
        f1=200*cm.diagonal()/(te+cm.sum(0))
        recall=100*cm.diagonal()/te
        precision=100*cm.diagonal()/np.maximum(1,cm.sum(0))
        if fresh:assert abs(f1.mean()-r['F1'])<1e-7
        fits.append(dict(dataset=d,seed=s,task=t,tag=tag,origin=item.get('origin','new'),uses=len(item['uses']),
                    **(ev[p+'cost.json'] if fresh else {})))
        for m,ix in item['uses']:
            k=len(ix)
            assert sorted(ix)==item['cols']
            fields=[plan['names'][i] for i in ix]
            key=dict(dataset=d,task=t,seed=s,method=m,k=k)
            seeds.append(dict(**key,F1=f1.mean(),acc=100*cm.trace()/cm.sum(),BA=recall.mean(),
                rare_F1=f1[rare].mean(),rare_R=recall[rare].mean(),rare=' | '.join(labels[i] for i in rare),
                attack_R=recall[1] if t=='B' else None,FPR=100-recall[0] if t=='B' else None,
                val=100*max(r['validation']),depth=str(r['depth']),fields=' | '.join(fields),split=plan['split']))
            for i,label in enumerate(labels):
                classes.append(dict(**key,label=label,minority=i in rare,n=int(te[i]),P=precision[i],R=recall[i],F1=f1[i]))
            ref=paths[f'{d}_{s}_{t}_GB.json']
            if m.startswith('Context-'):
                z=ev[f'{d}_{s}_{t}_context.json'][m.split('-')[1]]
                assert ix[:4]==ref['cols'][:4] and z['cols']==ix
                assert z['target']==ref['steps'][3]['balls']
            else:
                a=paths[f'{d}_{s}_{t}_{m}.json']
                assert a['cols'][:k]==ix and a['names']==plan['names']
                if m!='GB' or k!=5:continue
                z=a['steps'][3]
            context.append(dict(**key,field=fields[-1],balls=z['balls'],target=z['target'],radius=z['radius'],
                overlap=z['overlap'],separation=z['separation'],margin=z['margin'],purity=z['purity'],
                F1=f1.mean(),rare_F1=f1[rare].mean(),same=ix[-1]==ref['cols'][4]))
cost=write(fits,'fits')
ct=write(context,'context')
df=write(seeds,'seeds')
write(classes,'classes')
assert len(ct)==100 and len(df)==880 and not df.duplicated(keys+['seed']).any()
print('fits',cost.groupby(['dataset','origin']).size().to_string())
summ=[];pairs=[];freq=[]
for (d,t,m,k),a in df.groupby(keys):
    ref=df[(df.dataset==d)&(df.task==t)&(df.method=='GB')&(df.k==k)].set_index('seed')
    assert len(a)==len(ref)==5
    key=dict(dataset=d,task=t,method=m,k=k)
    sel=[v.split(' | ') for v in a.fields]
    for f in sorted(set(sum(sel,[]))):freq.append(dict(**key,field=f,times=sum(f in z for z in sel)))
    j=[];rho=[];prefix=[]
    for x,y in combinations(sel,2):
        union=sorted(set(x)|set(y))
        j.append(len(set(x)&set(y))/len(union))
        rho.append(spearmanr(*[[p.index(f) if f in p else k for f in union] for p in (x,y)])[0])
        prefix.append(next((i for i,(u,v) in enumerate(zip(x,y)) if u!=v),k))
    vals=a.set_index('seed')
    delta=ref.F1-vals.F1
    rare=ref.rare_F1-vals.rare_F1
    for s in vals.index:pairs.append(dict(**key,seed=s,GB_minus_method=delta[s],rare_delta=rare[s],
        same_set=set(ref.fields[s].split(' | '))==set(vals.fields[s].split(' | '))))
    summ.append(dict(**key,F1=a.F1.mean(),sd=a.F1.std(),min_F1=a.F1.min(),acc=a.acc.mean(),BA=a.BA.mean(),
        rare_F1=a.rare_F1.mean(),rare_R=a.rare_R.mean(),FPR=a.FPR.mean(),attack_R=a.attack_R.mean(),
        J=np.mean(j),rho=np.mean(rho),prefix=np.mean(prefix),GB_minus_method=delta.mean(),
        GB_wins=(delta>1e-8).sum(),ties=(abs(delta)<1e-8).sum(),GB_rare_delta=rare.mean()))
write(summ,'summary');write(pairs,'pairs');write(freq,'frequency')
prior=pd.read_csv('verified/norm_Oqp6OKNL/report/E2_standard.csv')
for row in (r for r in summ if r['method']=='GB'):
    b=prior[(prior.dataset==row['dataset'])&(prior.task==row['task'])&(prior.method==row['task'])&(prior.k==row['k'])]
    assert len(b)==1 and abs(b.iloc[0].F1_mean-row['F1'])<1e-6
print('validated',len(df),len(ct),len(cost))
if strict:
    bench=write([r for runs in unpack('bench').values() for r in runs],'benchmark_runs')
    assert len(bench)==400
    q=bench.groupby(['dataset','task','seed','k','active'])['seconds'].mean().unstack()
    q.columns=['full','pruned']
    q['speedup']=q.full/q.pruned
    write(q.reset_index(),'benchmark')
    block=write([r for runs in unpack('blocks').values() for r in runs],'block_runs')
    assert len(block)==400
    f=block.groupby(['dataset','task','seed','k','active']).seconds.mean().unstack()
    f.columns=['cached','cached_pruned']
    f['speedup']=f.cached/f.cached_pruned
    write(f.reset_index(),'block_benchmark')
    sensitivity=df.merge(pd.read_csv(P/'unconstrained/seeds.csv'),on=keys+['seed'],suffixes=('','_before'))
    sub=sensitivity[sensitivity.method.isin(['LocalMatch','CART','KMeans'])].copy()
    sub['change']=sub.F1-sub.F1_before
    write(sub[keys+['seed','fields_before','fields','F1_before','F1','change']],'sensitivity')
