"""Check coverage and reconstruct E1/E2/E3 tables from the exported aggregates."""
from pathlib import Path
import sys,json,csv,itertools,hashlib
from statistics import mean,median
import numpy as np
p=Path(sys.argv[1])
def read(f): return json.loads(f.read_text(encoding='utf8'))
def collect(folder):
    return [r for f in sorted((p/folder).glob('[EX]*.json')) for r in read(f)]
def dump(file,rows):
    with (p/(file+'.csv')).open('w',encoding='utf-8-sig',newline='') as fh:
        w=csv.DictWriter(fh,fieldnames=rows[0].keys())
        w.writeheader();w.writerows(rows)
def grouped(rows,keys):
    key=lambda r: tuple(r[k] for k in keys.split())
    for v,rs in itertools.groupby(sorted(rows,key=key),key):
        yield v,list(rs)
def avg(x): return mean(x) if x else None
def med(x): return median(x) if x else None
def fmt(x): return round(x,4) if isinstance(x,float) else x
def show(x): print(' '.join(str(fmt(v)) for v in x.values()))
cost,regions,shift=map(collect,['cost','regions','shift'])
pairs=read(p/'regions/overlap.json')
assert [len(cost),len(regions),len(shift)]==[480,300,24]
assert all(read(p/f/'complete.json')['tasks']==n for f,n in [('cost',120),('regions',120),('shift',24)])
assert (p/'space.json').read_bytes()==(p/'regions/space.json').read_bytes()
for ds in ['X','Edge']:
    hashes={(r['seed'],r['fold'],r['sha']) for r in cost+regions if r['ds']==ds}
    assert len(hashes)==15
    for (seed,mode,k),a in grouped([r for r in regions if r['ds']==ds],'seed mode k'):
        assert sorted(r['fold'] for r in a)==[1,2,3]
        assert sum(r['test'] for r in a)==(820834 if ds=='X' else 157800)
for r in regions:
    assert sum(x[1] for x in r['leaves'])==r['train']
    assert abs(sum(x[3] for x in r['leaves'])-r['total'])<1e-8
    assert len(r['changes']) in (0,15)
    if r['changes']:
        assert len({c['n'] for c in r['changes']})==1
        assert sorted(c['arm'] for c in r['changes'])==sorted(['high','low','random']*5)
    for arm in ['high','low','random']:
        a=[c for c in r['changes'] if c['arm']==arm]
        r[arm]=avg([c['f1_drop'] for c in a])
        r[arm+'_change']=avg([c['changed'] for c in a])
    r['field']=r['fields'][-1]
    r['valid']=bool(r['changes'])
    r['multi']=r['groups']>1
    r['test_gain']=100*(r['test_majority']-r['test_root'])
    r['positive_fraction']=r['positive']/r['groups']
    r['median_size']=r['size'][2]
    r['purity_gain']=100*(r['purity']-r['root'])
    r['effective']=bool(r['valid'] and r['high_change']>0 and r['low_change']>0)
dump('folds',[{k:v for k,v in r.items() if k not in ['changes','projection','leaves','labels']} for r in regions])
dump('interventions',[dict(ds=r['ds'],seed=r['seed'],fold=r['fold'],k=r['k'],mode=r['mode'],field=r['field'],**c) for r in regions for c in r['changes']])
dump('costs',cost); dump('shift_hosts',shift);dump('anchors',pairs)
rows=[];e2=[]
for (ds,k,mode),a in grouped(regions,'ds k mode'):
    assert len(a)==15
    ok=[r for r in a if r['valid']]
    eff=[r for r in ok if r['effective']]
    multi=[r for r in a if r['multi'] and r['share'] is not None]
    pairs0=[r for r in pairs if r['ds']==ds and r['mode']==mode and r['k']==k and r['jaccard'] is not None]
    exact=[r['jaccard'] for r in pairs0 if r['exact']]
    e=dict(ds=ds,k=k,mode=mode,multi=len(multi),groups=median(r['groups'] for r in a),
        positive=median(r['positive'] for r in a),purity_gain=mean(r['purity_gain'] for r in a),
        test_gain=mean(r['test_gain'] for r in a),top_share=med([r['share'] for r in multi]),
        top_test=med([r['test_share'] for r in multi if r['test_share'] is not None]),
        exact=len(exact),all_pairs=len(pairs0),J=med(exact),field_count=len(set(r['field'] for r in a)),
        single_gain=sum(r['groups']==1 and r['stops'].get('gain',0) for r in a),
        single_small=sum(r['groups']==1 and r['stops'].get('no_split',0) for r in a))
    rows.append(e);show(e)
    delta=lambda r:r['high']-r['low']
    seed_d=[mean(delta(r) for r in group) for _,group in grouped(ok,'seed') if len(group)==3]
    x=dict(ds=ds,k=k,mode=mode,n=len(ok),both_changed=len(eff),high=avg([r['high'] for r in ok]),
        low=avg([r['low'] for r in ok]),random=avg([r['random'] for r in ok]),
        higher=sum(delta(r)>1e-9 for r in ok),above_random=sum(r['high']>r['random']+1e-9 for r in ok),
        high_changed=avg([r['high_change'] for r in ok]),low_changed=avg([r['low_change'] for r in ok]),
        both_delta=avg([delta(r) for r in eff]),complete_seeds=len(seed_d),win_seeds=sum(t>1e-9 for t in seed_d),
        n_median=med([r['changes'][0]['n'] for r in ok]))
    e2.append(x)
for x in e2:show(x)
dump('E1',rows);dump('E2',e2)
timing=[]
for (ds,mode,pct,d,leaf,k),a in grouped(cost,'ds mode pct d_limit leaf k'):
    assert len(a)==(15 if pct==100 and d==0 and leaf==32 else 3)
    e=dict(ds=ds,mode=mode,pct=pct,d_limit=d,leaf=leaf,k=k,count=len(a),
        **{col:median(r[col] for r in a) for col in ['d','n','seconds','build','score','peak_MiB','groups']})
    timing.append(e)
    if k==5:show(e)
dump('E3',timing)
print('PASS',len(regions),len(cost),len(shift),len(pairs),sum(len(r['changes']) for r in regions))
if (p/'matched').is_dir():
    a=[read(f) for f in sorted((p/'matched').glob('[EX]*.json'))]
    assert len(a)==read(p/'matched/complete.json')['tasks']==92
    for r in a:
        assert len(r['reps'])==(5 if r['changed']>=32 else 0)
        for t in ['high','low','random']:r[t]=avg([v[t] for v in r['reps']])
    dump('matched_folds',a)
    results=[]
    for (ds,k,mode),items in grouped(a,'ds k mode'):
        valid=[r for r in items if r['reps']]
        e=dict(ds=ds,k=k,mode=mode,attempted=len(items),valid=len(valid),
            changes=med([r['changed'] for r in valid]),high=avg([r['high'] for r in valid]),
            low=avg([r['low'] for r in valid]),random=avg([r['random'] for r in valid]),
            gt_low=sum(r['high']>r['low']+1e-9 for r in valid),
            gt_random=sum(r['high']>r['random']+1e-9 for r in valid))
        show(e);results.append(e)
    dump('matched_summary',results)

