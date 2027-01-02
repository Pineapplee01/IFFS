"""Resolve historical field sets and test confusion matrices. Never infer missing FSNID prefixes."""
from pathlib import Path
import csv,json,ast,re
V=Path('verified')
C=V/'comparison_q3tI8D3T'
H=V/'hierarchy_first_20270102/a100'
R=V/'holdout_20270101_212325'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def rows(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
out={}
for p in (H/'paths').glob('*_*.json'):
    prior=read(p)
    ds,s,names=prior['ds'],prior['seed'],prior['names']
    split=read(R/(ds+'.json'))['splits'][str(s)]
    assert split['sha256']==prior['split']
    out[p.stem]=dict(names=names,split=prior['split'],choices={},cache={})
def cols(a,fields):return [a['names'].index(f) for f in fields]
def cache(a,t,ix,r,p):
    if not ix or 'cm' not in r:return
    key=t+'_'+'_'.join(map(str,sorted(ix)))
    if key in a['cache']:assert a['cache'][key]['cm']==r['cm'],(p,key)
    a['cache'][key]=dict(cm=r['cm'],validation=r['validation'],depth=r['depth'],origin=p.as_posix())
for r in rows(R/'results.csv'):
    a=out[r['dataset']+'_'+r['seed']]
    ix=cols(a,ast.literal_eval(r['fields']))
    if sorted(ix)==ast.literal_eval(r['columns']):
        cache(a,r['task'][0].upper(),ix,dict(cm=ast.literal_eval(r['cm']),validation=ast.literal_eval(r['validation']),depth=int(float(r['depth'])) if r['depth'] else None),R/'results.csv')
for r in rows(C/'runs.csv'):
    a=out[r['dataset']+'_'+r['seed']]
    assert a['split']==r['split_sha']
    t,m,k=r['task'][0].upper(),r['method'],int(r['k'])
    if m=='SFS' or (m=='Stop' and k not in (2,3,5,8,12)):continue
    ix=cols(a,r['fields'].split(' | ')) if k else []
    assert len(ix)==k
    a['choices'][f'{t}_{m}_{k}']=ix
for p in C.glob('runs/compare*/*/metrics.json'):
    r=read(p)
    a=out[r['ds']+'_'+str(r['seed'])]
    t=r['task'][0].upper()
    ix=cols(a,r['fields'])
    cache(a,t,ix,r,p)
    if r['method']=='FSNID':
        keep=list(range(len(a['names'])))
        for j,act in re.findall(r'Feature (\d+) (included|excluded):',(p.parent/'trace.log').read_text()):
            if act=='excluded':keep.remove(int(j))
            if len(keep) in (2,3,5,8,12):a['choices'].setdefault(f'{t}_FS-prefix_{len(keep)}',keep.copy())
        assert keep==ix
for stem,a in out.items():
    for p in (V/'paired_tasks_20270102'/stem).glob('*/result.json'):
        r=read(p)
        cache(a,r['task'],r['cols'],r,p)
    folder=H/'evaluation'/stem
    plan=read(folder/'plan.json')
    assert plan['split']==a['split']
    for i,item in enumerate(plan['items']):
        p=folder/str(i)/'result.json'
        if item['target'] in ('M','B') and p.exists():cache(a,item['target'],item['cols'],read(p),p)
    print(stem,len(a['cache']),len(a['choices']))
with (V/'norm_Oqp6OKNL/history.json').open('x') as f:json.dump(out,f)
