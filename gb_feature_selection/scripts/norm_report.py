"""Summarize complete five-seed comparisons and preserve paired outcomes."""
from pathlib import Path
from itertools import combinations
import json,sys
import pandas as pd
import numpy as np
from scipy.stats import rankdata
V=Path('verified')
P=V/'norm_Oqp6OKNL'
src=P/'paths'
evaldir=P/'evaluation'
out=P/sys.argv[1]
out.mkdir()
def load(p):return json.loads(p.read_text(encoding='utf8'))
def write(table,name):
    table.to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig',float_format='%.9g')
def mean(x):return np.mean(list(x))
def rankcorr(a,b):
    if min(np.ptp(a),np.ptp(b))==0:return np.nan
    return np.corrcoef(rankdata(a),rankdata(b))[0,1]
def jac(a,b):return len(set(a)&set(b))/len(set(a)|set(b))
def prefix(a,b):
    return next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)))
def union_rho(a,b):
    # Compare top-k paths only. Unselected union members share rank k+1.
    union=sorted(set(a)|set(b))
    return rankcorr(*[np.array([p.index(f) if f in p else len(p) for f in union]) for p in (a,b)])
def save_rows(rows,name):
    df=pd.DataFrame(rows)
    write(df,name)
    return df
modes=['Raw','Range','Std','Rank','Fixed','D','A','Range-noCW','Range-noRC','Range-neither']
budgets=[2,3,5,8,12]
registry={d:load(V/'holdout_20270101_212325'/(d+'.json')) for d in ['Edge','X']}
steps=[];time_rows=[];runs=[];labels=[];costs=[];frequencies=[];stability=[]
for p in sorted(src.glob('*.json')):
    a=load(p)
    d,s,m=a['ds'],a['seed'],a['mode']
    meta=registry[d]['splits'][str(s)]
    assert meta['sha256']==a['split']
    n=meta['sizes'][0]
    names=a['names']
    rtime=0
    for k,z in enumerate(a['steps'],1):
        assert names[a['cols'][k-1]]==z['field']
        if m not in modes:continue
        mat=np.array(list(z['scores'].values()))
        f=list(z['scores']).index(z['field'])
        b,t,u,v,w=mat.T
        assert w[f]>=max(w)-1e-12 and len(b)==len(names)-k+1
        assert z['min_size']>=32 and z['balls']*z['min_size']<=n
        if m.startswith('Range'):
            for raw,norm in [(b,u),(t,v)]:
                x=(raw-min(raw))/np.ptp(raw) if np.ptp(raw)>1e-12 else np.zeros(len(raw))
                assert np.allclose(x,norm)
        conflict=not np.any((b>=max(b)-1e-12)&(t>=max(t)-1e-12))
        rtime+=z['rebuild']
        steps.append(dict(dataset=d,seed=s,method=m,k=k,field=z['field'],N=n,parents=z['parents'],balls=z['balls'],
            min_size=z['min_size'],median_size=z['median_size'],purity=z['purity'],N_per_ball=n/z['balls'],
            candidates=len(b),D=b[f],A=t[f],D_sd=b.std(),A_sd=t.std(),D_mean=b.mean(),A_mean=t.mean(),
            D_span=np.ptp(b),A_span=np.ptp(t),sd_ratio=t.std()/b.std() if b.std()>0 else np.nan,
            norm_sd_ratio=v.std()/u.std() if u.std()>0 else np.nan,rho=rankcorr(b,t),conflict=conflict,
            Dwin=bool(b[f]>=max(b)-1e-12),Awin=bool(t[f]>=max(t)-1e-12),
            seconds=z['seconds'],rebuild_s=rtime,rebuild_share=rtime/z['seconds']))
    time_rows.append(dict(dataset=d,seed=s,method=m,length=len(a['cols']),seconds=a['seconds'],cpu=a['cpu'],
             peak_process_MiB=a['rss']/1024,fields=' | '.join(names[i] for i in a['cols'])))
e=save_rows(steps,'E1_steps')
save_rows(time_rows,'E4_cost')
agg=[]
for (d,m),g in e.groupby(['dataset','method']):
    for k in budgets:
        r=g[g.k<=k];f=r[r.conflict];z=g[g.k==k]
        agg.append(dict(dataset=d,method=m,k=k,n=len(z),median_ratio=r.sd_ratio.median(),
            scaled_ratio=r.norm_sd_ratio.median(),rho=r.rho.mean(),conflicts=len(f),Dwins=f.Dwin.sum(),
            Awins=f.Awin.sum(),compromise=len(f)-f.Dwin.sum()-f.Awin.sum(),
            evaluations=r.candidates.sum()/5,balls=z.balls.mean(),purity=z.purity.mean(),
            min_support=z.min_size.min(),samples_per_ball=z.N_per_ball.mean(),seconds=z.seconds.mean(),
            rebuild_s=z.rebuild_s.mean(),rebuild_fraction=z.rebuild_share.mean()))
save_rows(agg,'E1_E4_summary')
if len(sys.argv)>2 and sys.argv[2]=='paths':sys.exit()
for p in sorted(evaldir.glob('*/plan.json')):
    a=load(p)
    d,s,names=a['ds'],a['seed'],a['names']
    reg=registry[d]
    split=reg['splits'][str(s)]
    assert split['sha256']==a['split'] and not split['cross_group_overlap']
    rare=1+np.argsort(split['counts'][0][1:],kind='stable')[:3]
    for tag,r in a['items'].items():
        t=r['target']
        y=reg['labels'] if t=='M' else ['Normal','Attack']
        target=np.array(split['counts'][2])
        if t=='B':target=np.array([target[0],target[1:].sum()])
        q=p.parent/tag
        if 'cache' in r:
            x=r['cache'];origin=x['origin']
        else:
            x=load(q/'result.json');origin='fresh'
            lock=load(q/'lock.json')
            assert all(x[k]==v for k,v in lock.items())
        assert x['depth']==[20,None][np.argmax(x['validation'])]
        cm=np.array(x['cm'])
        assert np.array_equal(cm.sum(1),target)
        precision=100*cm.diagonal()/cm.sum(0).clip(1)
        recall=100*cm.diagonal()/target
        f1=200*cm.diagonal()/(cm.sum(0)+target)
        if origin=='fresh':assert abs(f1.mean()-x['F1'])<1e-7
        costs.append(dict(dataset=d,seed=s,task=t,key=tag,k=len(r['cols']),origin=origin,
                          uses=len(r['methods']),**(load(q/'cost.json') if origin=='fresh' else {})))
        for sup,m,ix in r['methods']:
            assert sorted(ix)==r['cols']
            key=dict(dataset=d,seed=s,supervision=sup,method=m,k=len(ix),task=t)
            runs.append(dict(**key,F1=f1.mean(),Acc=100*cm.trace()/cm.sum(),BA=recall.mean(),
                FPR=100-recall[0] if t=='B' else None,attack_R=recall[1] if t=='B' else None,
                rare_F1=f1[rare].mean() if t=='M' else None,rare_R=recall[rare].mean() if t=='M' else None,
                validation=100*max(x['validation']),depth=str(x['depth']),origin=origin,split=a['split'],
                fields=' | '.join(names[j] for j in ix)))
            for i,name in enumerate(y):
                labels.append(dict(**key,label=name,rare=bool(t=='M' and i in rare),N=target[i],P=precision[i],R=recall[i],F1=f1[i]))
save_rows(costs,'fits')
save_rows(labels,'classes')
df=save_rows(runs,'seeds')
keys=['dataset','supervision','method','k']
assert not df.duplicated(keys+['task','seed']).any()
standard=df[df.task==df.supervision]
cols=['F1','Acc','BA','attack_R','FPR','rare_F1','rare_R']
def summarize(frame,name):
    tab=frame.groupby(keys+['task'])[cols].agg(['mean','std'])
    tab.columns=['_'.join(x) for x in tab.columns]
    tab['seeds']=frame.groupby(keys+['task']).size()
    write(tab.reset_index(),name)
summarize(standard,'E2_standard')
summarize(df,'E2_all')
natural=[]
for (d,t,m),g in standard[standard.method.isin(['GBNRS','GBDH','FSNID','All'])].groupby(['dataset','task','method']):
    assert g.seed.nunique()==len(g)<=5
    natural.append(dict(dataset=d,task=t,method=m,n=len(g),empty=5-len(g),
                    k_min=g.k.min() if len(g)==5 else 0,k_mean=g.k.sum()/5,k_max=g.k.max(),
                    F1=g.F1.mean(),sd=g.F1.std(),BA=g.BA.mean(),Acc=g.Acc.mean()))
save_rows(natural,'E2_natural')
ref=pd.read_csv(V/'comparison_q3tI8D3T/runs.csv')
for row in ref.itertuples():
    if row.method in ('SFS','FSNID5') or not row.k or (row.method=='Stop' and row.k not in budgets):continue
    sub=standard[(standard.dataset==row.dataset)&(standard.task==row.task[0].upper())&
                 (standard.method==row.method)&(standard.seed==row.seed)&(standard.k==row.k)]
    assert len(sub)==1 and abs(sub.iloc[0].F1-100*row.f1)<1e-7,(row.dataset,row.task,row.method,row.seed,row.k)
shared=df.pivot(index=keys+['seed','fields'],columns='task',values='F1').dropna().reset_index()
write(shared,'shared_seeds')
summary=[]
for key,g in shared.groupby(keys):
    d,t,m,k=key
    paths=[x.split(' | ') for x in g.fields]
    entry=dict(zip(keys,key))
    if len(g)<5:continue
    pairs=list(combinations(paths,2))
    assert len(pairs)==10
    freq={f:sum(f in x for x in paths) for f in set(sum(paths,[]))}
    for f,count in sorted(freq.items()):frequencies.append(dict(**entry,field=f,count=count))
    stat=dict(J=mean(jac(x,y) for x,y in pairs),prefix=mean(prefix(x,y) for x,y in pairs),
              rho=mean(union_rho(x,y) for x,y in pairs) if m!='FS-prefix' else np.nan)
    summary.append(dict(**entry,**stat,B=g.B.mean(),B_sd=g.B.std(),M=g.M.mean(),M_sd=g.M.std(),
             B_min=g.B.min(),M_min=g.M.min()))
save_rows(frequencies,'E4_frequency')
tab=pd.DataFrame(summary)
paired=[]
for (d,k),g in tab.groupby(['dataset','k']):
    for i,r in g.iterrows():
        dom=g[(g.B>=r.B)&(g.M>=r.M)&((g.B>r.B)|(g.M>r.M))]
        tab.loc[i,'dominated_by']=' | '.join(dom.supervision+'-'+dom.method)
        sub=shared[(shared.dataset==d)&(shared.k==k)]
        ref=sub[(sub.supervision==r.supervision)&(sub.method==r.method)].set_index('seed')
        for test in ('Range','Raw','Fixed','Rank','Std'):
            a=sub[(sub.supervision=='M')&(sub.method==test)].set_index('seed')
            assert len(a)==5
            b=a.B-ref.B;z=a.M-ref.M
            paired.append(dict(dataset=d,k=k,test=test,ref=r.supervision+'-'+r.method,
                dB=b.mean(),dM=z.mean(),winB=sum(b>1e-8),winM=sum(z>1e-8),both=sum((b>1e-8)&(z>1e-8)),
                lose=sum((b< -1e-8)&(z< -1e-8)),trade=sum(b*z< -1e-12),
                same=sum((abs(b)<1e-8)&(abs(z)<1e-8)),same_set=sum(set(a.fields[i].split(' | '))==set(ref.fields[i].split(' | ')) for i in a.index)))
write(tab,'E2_shared')
write(tab[tab.method.isin(modes)],'E3_ablation')
save_rows(paired,'paired')
old=pd.read_csv(V/'forward_Z8MWiwBX/seeds.csv')
old=old[old.method=='NoBIC']
geom=standard[standard.method=='M'].merge(old,on=['dataset','seed','k'],suffixes=('','_old'))
assert len(geom)==50 and all(geom.split==geom.split_sha)
geom['delta']=geom.F1-geom.macro_F1
write(geom[['dataset','seed','k','F1','macro_F1','delta','seconds','split']],'geometry')
for d in ['Edge','X']:
 for m in modes+['M','B']:
    assert len(tab[(tab.dataset==d)&(tab.method==m)])==5,(d,m)
for r in pd.read_csv(V/'hierarchy_first_20270102/a100/report/seeds.csv').itertuples():
    if r.method not in ['H','M']:continue
    q=shared[(shared.dataset==r.dataset)&(shared.seed==r.seed)&(shared.method==('Raw' if r.method=='H' else 'M'))&(shared.k==r.k)]
    assert len(q)==1 and np.allclose(q[['B','M']].values,[[r.B,r.M]],atol=1e-7,rtol=0)
print(len(df),'rows',len(costs),'unique fits',len(shared),'shared pairs')
