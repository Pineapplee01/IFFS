"""Verify the boundary study from result archives. No raw sample inputs needed."""
import json,tarfile,sys
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

P=Path('verified/boundary_AcAvj3GJ')
old=Path('verified/partition_lpuTcdSu/report')
out=P/sys.argv[1]
out.mkdir()
def unpack(name):
    with tarfile.open(P/(name+'.tgz')) as z:
        return {e.name.removeprefix('./'):json.load(z.extractfile(e)) for e in z if e.isfile() and e.name.endswith('.json')}
def export(rows,stem):
    f=pd.DataFrame(rows)
    f.to_csv(out/(stem+'.csv'),index=False,encoding='utf-8-sig',float_format='%.10g')
    return f
meta={d:json.loads(Path('verified/holdout_20270101_212325',d+'.json').read_text()) for d in ['Edge','X']}
paths=unpack('paths')
steps=[];seedrows=[];classes=[];fits=[];pairs=[];summary=[];freq=[]
ks=(2,3,5,8,12)
keys=['dataset','task','method','k']
assert len(paths)==180
for p,a in sorted(paths.items()):
    d,t,s,m=a['ds'],a['task'],a['seed'],a['method']
    reg=meta[d]['splits'][str(s)]
    assert not reg['cross_group_overlap'] and a['split']==reg['sha256'] and a['n']==reg['sizes'][0]
    assert len(set(a['cols']))==len(a['steps'])==len(a['cols'])
    full=paths[f'{d}_{s}_{t}_Full.json']
    for k,b in enumerate(a['steps'],1):
        f=b['field']
        assert a['names'][a['cols'][k-1]]==f and b['min_size']>=32
        if m.startswith('Tree'):assert b['balls']==full['steps'][k-1]['balls']
        elif m!='Rebuild':assert b['balls']>=b['parents']
        if m not in ('Rebuild','Tree','TreeLocal') and k>1:assert b['balls']<=2*b['parents']
        assert all(i!=j and c!=v for i,c,j,v,w in b['edges'])
        assert all(i==j and c!=v for i,c,j,v,w in b['rare'])
        scores=b['scores'];L,E,R,H=scores[f]
        assert abs(b['peak']-max(v[0] for v in scores.values()))<1e-10
        assert max(abs(v[3]-(v[0]+b['peak']*(.35*v[1]+.20*v[2]))) for v in scores.values())<1e-10
        assert H>=max(v[3] for v in scores.values())-1e-12
        def changes(we,wr):
            v={j:l+b['peak']*(we*e+wr*r) for j,(l,e,r,h) in scores.items()}
            return f!=next(j for j,u in v.items() if u>=max(v.values())-1e-12)
        steps.append(dict(dataset=d,task=t,method=m,k=k,seed=s,field=f,L=L,E=E,R=R,score=H,
            parent_count=b['parents'],balls=b['balls'],min_size=b['min_size'],purity=b['purity'],
            radius=b['radius'],edges=len(b['edges']),rare_pairs=len(b['rare']),trials=b['trials'],
            tie_splits=b['tie_splits'],vs_local=changes(0,0),vs_noedge=changes(0,.20),vs_norare=changes(.35,0),
            seconds=b['seconds'],update=b['update'],other=b['seconds']-b['update'],
            peak_MiB=a['peak_MiB'] if k==12 else None,cpu=a['cpu'] if k==12 else None))
st=export(steps,'steps')
assert (st.groupby(['dataset','task','seed','method']).size()==12).all()
divergence=[]
for (d,t,s),block in st.groupby(['dataset','task','seed']):
    ordered=block.pivot(index='k',columns='method',values='field')
    for method in ordered.columns.drop('Full'):
        diff=ordered[ordered.Full!=ordered[method]]
        k=int(diff.index[0]) if len(diff) else None
        row=dict(dataset=d,task=t,seed=s,method=method,first_change=k)
        if k:
            b=paths[f'{d}_{s}_{t}_Full.json']['steps'][k-1]
            for key,name in [('full',ordered.loc[k,'Full']),('alternative',ordered.loc[k,method])]:
                row[key]=name
                # Both candidates evaluated on the Full partition, even for Tree.
                row.update({key+'_'+metric:value for metric,value in zip('LERS',b['scores'][name])})
        divergence.append(row)
export(divergence,'first_change')
print('steps',len(st),st.groupby('method').size().to_dict())
export(st[st.k.isin(ks)].groupby(keys)[['parent_count','balls','min_size','purity','radius','edges','rare_pairs','trials','seconds','update','other','peak_MiB','cpu']].mean().reset_index(),'cost')
if len(sys.argv)>2:sys.exit()
controls=export([r for run in unpack('null').values() for r in run],'geometry_null')
timing=export([r for run in unpack('timing').values() for r in run],'timing')
assert len(timing)==480
paired=timing.pivot(index=['dataset','task','seed','k'],columns='mode',values='seconds')
paired['speedup']=paired.Rebuild/paired.Incremental
export(paired.reset_index(),'timing_pairs')
assert len(controls)==840
controls['fraction']=controls.replaced/controls.edges.replace(0,np.nan)
export(controls.groupby(['dataset','task','mode']).agg(trials=('rep','size'),changed=('changed','sum'),
        mean_rewired=('fraction','mean'),rewired_runs=('replaced',lambda x:(x>0).sum())).reset_index(),'geometry_null_summary')
ev=unpack('evaluation')
for name,a in sorted(ev.items()):
    if not name.endswith('/plan.json'):continue
    d,s=a['ds'],a['seed']
    reg=meta[d]['splits'][str(s)]
    assert a['split']==reg['sha256']
    for tag,r in a['items'].items():
        t=r['target'];p=name.split('/')[0]+'/'+tag+'/'
        fresh='cache' not in r
        x=ev[p+'result.json'] if fresh else r['cache']
        if fresh:assert all(x[q]==v for q,v in ev[p+'lock.json'].items())
        assert x['depth']==[20,None][int(np.argmax(x['validation']))]
        cm=np.array(x['cm'])
        tr=np.array(reg['counts'][0]);te=np.array(reg['counts'][2])
        labels=meta[d]['labels']
        if t=='B':
            tr,te=[np.array([u[0],sum(u[1:])]) for u in (tr,te)]
            labels=['Normal','Attack']
        rare=[int(tr.argmin())] if t=='B' else np.argsort(tr[1:],kind='stable')[:3]+1
        assert np.array_equal(cm.sum(1),te)
        f1=200*cm.diagonal()/(te+cm.sum(0))
        recall=100*cm.diagonal()/te
        precision=100*cm.diagonal()/cm.sum(0).clip(1)
        if fresh:assert abs(x['F1']-f1.mean())<1e-7
        fits.append(dict(dataset=d,task=t,seed=s,tag=tag,origin=r.get('origin','new'),uses=len(r['uses']),
                         **(ev[p+'cost.json'] if fresh else {})))
        for m,ix in r['uses']:
            assert sorted(ix)==r['cols']
            k=len(ix)
            if m.startswith('Fixed'):
                ref=paths[f'{d}_{s}_{t}_Full.json']
                assert ix[:4]==ref['cols'][:4] and k==5
            else:assert ix==paths[f'{d}_{s}_{t}_{m}.json']['cols'][:k]
            key=dict(dataset=d,task=t,seed=s,method=m,k=k)
            seedrows.append(dict(**key,F1=f1.mean(),acc=100*cm.trace()/cm.sum(),BA=recall.mean(),
                rare_F1=f1[rare].mean(),rare_R=recall[rare].mean(),rare=' | '.join(labels[i] for i in rare),
                attack_R=recall[1] if t=='B' else None,FPR=100-recall[0] if t=='B' else None,
                val=100*max(x['validation']),depth=str(x['depth']),fields=' | '.join(a['names'][i] for i in ix),split=a['split']))
            for i,label in enumerate(labels):
                classes.append(dict(**key,label=label,minority=i in rare,n=int(te[i]),P=precision[i],R=recall[i],F1=f1[i]))
f=export(fits,'fits')
print('fits',len(f),'new',sum(f.origin=='new'))
export(classes,'classes')
new=export(seedrows,'seeds')
assert (new.groupby(keys).size()==5).all()
assert set(new.k)==set(ks)
assert new.F1.notna().all() and new.rare_F1.notna().all()
print('rows',len(new))
prior=pd.read_csv(old/'seeds.csv')
assert set(zip(new.dataset,new.seed,new.split))==set(zip(prior.dataset,prior.seed,prior.split))
df=pd.concat([new,prior[prior.method.isin(['GB','CART','KMeans','Local','LocalMatch','Global','Random'])]],ignore_index=True)
assert not df.duplicated(keys+['seed']).any()
for (d,t,m,k),a in df.groupby(keys):
    key=dict(dataset=d,task=t,method=m,k=k)
    paths0=[r.split(' | ') for r in a.fields]
    for field in sorted(set(sum(paths0,[]))):freq.append(dict(**key,field=field,count=sum(field in p for p in paths0)))
    js=[];rho=[]
    for x,y in combinations(paths0,2):
        u=sorted(set(x)|set(y))
        js.append(len(set(x)&set(y))/len(u))
        rho.append(spearmanr(*[[p.index(v) if v in p else k for v in u] for p in (x,y)])[0])
    summary.append(dict(**key,n=len(a),F1=a.F1.mean(),sd=a.F1.std(),minF1=a.F1.min(),acc=a.acc.mean(),BA=a.BA.mean(),
        rare_F1=a.rare_F1.mean(),rare_R=a.rare_R.mean(),attack_R=a.attack_R.mean(),FPR=a.FPR.mean(),J=np.mean(js),rho=np.mean(rho)))
    ref=df[(df.dataset==d)&(df.task==t)&(df.method=='Full')&(df.k==k)].set_index('seed')
    for row in a.itertuples():
        if row.seed not in ref.index:continue
        z=ref.loc[row.seed]
        delta=z.F1-row.F1
        pairs.append(dict(**key,seed=row.seed,delta=delta,rare_delta=z.rare_F1-row.rare_F1,
            same_set=set(row.fields.split(' | '))==set(z.fields.split(' | ')),
            win=delta>1e-7,tie=abs(delta)<=1e-7))
export(freq,'frequency');export(summary,'summary')
p=export(pairs,'paired_seeds')
export(p.groupby(keys).agg(n=('delta','size'),delta=('delta','mean'),rare_delta=('rare_delta','mean'),
    same_set=('same_set','sum'),wins=('win','sum'),ties=('tie','sum')).reset_index(),'paired')
assert len(st)==2160 and len(new)==960
std=pd.read_csv('verified/norm_Oqp6OKNL/report/E2_standard.csv')
std=std[std.method.isin(['MI','CMIM','mRMR','JMI','RF','P1','Stop','Fisher','ReliefF']) & (std.seeds==5)]
export(std,'external_baselines')
