"""Check test denominators, locks, reference replays and report paired results."""
import ast, csv, json, sys, itertools, statistics
from pathlib import Path
from collections import defaultdict
import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.table import Table, TableStyleInfo

root=Path('verified/comparison_q3tI8D3T')
ref=Path('verified/holdout_20270101_212325')
meta={ds:json.loads((ref/(ds+'.json')).read_text()) for ds in ('Edge','X')}
natural=('GBDH','SFS','GBNRS','FSNID')
fixed=('MI','CMIM','P1','Stop','mRMR','JMI','RF','Fisher','ReliefF')
seeds=[42,123,2024,3407,7777]
rows={}
def key(r):
    return r['ds'],r['task'],r['seed'],r['method'],r['k']
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
for r in read(ref/'results.csv'):
    a=dict(ds=r['dataset'],task=r['task'],seed=int(r['seed']),method=r['method'].replace('P1-BIC','P1'),
           k=int(r['k']),fields=ast.literal_eval(r['fields']),cm=ast.literal_eval(r['cm']),val=float(r['macro_f1_val']),
           f1=float(r['macro_f1']),balanced=float(r['balanced_accuracy']),accuracy=float(r['accuracy']),mcc=float(r['mcc']),
           source='holdout')
    rows[key(a)]=a
prior={(r['dataset'],r['task'],int(r['seed'])):r for r in read(Path('verified/reliable_20270101_222311/paired.csv')) if r['method']=='Stop' and int(r['k'])==5}
paths=list(root.glob('runs/compare*/*/metrics.json'))
for p in paths:
    r=json.loads(p.read_text())
    r['source']=p.parent.parent.name
    if r['k'] and not r.get('reuse'):
        lock,=p.parent.glob('lock_*.json')
        if sys.platform=='win32':lock=Path('\\\\?\\'+str(lock.resolve()))
        for name,v in json.loads(lock.read_text()).items():assert r[name]==v
        assert r['val']==max(r['validation']) and r['depth']==[20,None][r['validation'].index(r['val'])]
    old=rows.get(key(r))
    if old:
        assert old['source']=='holdout' and old['fields']==r['fields'] and old['cm']==r['cm'],key(r)
    if r['method']=='Stop' and r['k']==5:
        pre=prior[key(r)[:3]]
        assert r['fields'][-1]==pre['field'] and abs(100*r['f1']-float(pre['f1']))<1e-7
    rows[key(r)]=r

groups=defaultdict(list)
classes=defaultdict(list)
raw=[]
pairs=[]
def jaccard(a,b):
    a,b=set(a),set(b)
    return len(a&b)/len(a|b) if a|b else None
def avg(v):
    v=[x for x in v if x is not None]
    return statistics.mean(v) if v else None
def sd(v):
    return statistics.stdev(v) if len(v)>1 else None
def section(r):
    m,k=r['method'],r['k']
    if m in natural:return 'auto'
    if m=='All':return 'all'
    if k==5:return '5'
    if k in (2,3,8,12):return str(k)
    return 'match'
for ix,r in sorted(rows.items()):
    ds,t,s,m,k=ix
    split=meta[ds]['splits'][str(s)]
    assert split['cross_group_overlap']==0 and len(set(r['fields']))==k
    if k:
        cm=np.array(r['cm'])
        test=split['counts'][2]
        if t=='binary':test=[test[0],sum(test[1:])]
        assert np.array_equal(cm.sum(1),test)
        f=2*cm.diagonal()/(cm.sum(0)+cm.sum(1))
        rec=cm.diagonal()/cm.sum(1)
        assert abs(f.mean()-r['f1'])<1e-10 and abs(rec.mean()-r['balanced'])<1e-10
        assert abs(cm.trace()/cm.sum()-r['accuracy'])<1e-10
        if t=='multiclass' and section(r)!='match':
            for label,fi,ri,ni in zip(meta[ds]['labels'],f,rec,test):
                classes[ds,m,section(r),label].append((float(fi),float(ri),ni))
    sec=section(r)
    if sec!='match':groups[ds,t,sec,m].append(r)
    raw.append(dict(dataset=ds,task=t,seed=s,method=m,k=k,fields=' | '.join(r['fields']),
                    **{a:r.get(a) for a in ('val','f1','accuracy','balanced','mcc','seconds','cpu','rss_kib','source','reuse')},
                    split_sha=split['sha256']))
    if m in natural and k and (ds,t,s,'Stop',k) in rows:
        a=rows[ds,t,s,'Stop',k]
        pairs.append(dict(dataset=ds,task=t,seed=s,baseline=m,k=k,baseline_f1=100*r['f1'],stop_f1=100*a['f1'],
                          delta_pp=100*(a['f1']-r['f1']),overlap=jaccard(a['fields'],r['fields'])))
summary=[]
for (ds,t,sec,m),rr in sorted(groups.items()):
    if len(rr)<5 and m!='FSNID5':continue
    if m!='FSNID5':assert sorted(r['seed'] for r in rr)==seeds
    v=[r for r in rr if r['k']]
    js=[jaccard(a['fields'],b['fields']) for a,b in itertools.combinations(rr,2)]
    ks=[r['k'] for r in rr]
    f=[100*r['f1'] for r in v]
    summary.append(dict(dataset=ds,task=t,budget=sec,method=m,attempts=len(rr),valid=len(v),mean_k=avg(ks),min_k=min(ks),max_k=max(ks),
                   macro_F1_pct=avg(f),sd_pp=sd(f),acc_pct=avg([100*r['accuracy'] for r in v]),
                   balanced_pct=avg([100*r['balanced'] for r in v]),MCC=avg([r['mcc'] for r in v]),
                   Jaccard=avg(js),pairs=sum(x is not None for x in js),
                   wall_s=avg([r.get('seconds') for r in rr]),cpu_s=avg([r.get('cpu') for r in rr]),
                   peak_MiB=max([r.get('rss_kib',0)/1024 for r in rr]) or None))
paired=[]
for ds,t,base in sorted(set((p['dataset'],p['task'],p['baseline']) for p in pairs)):
    v=[p for p in pairs if (p['dataset'],p['task'],p['baseline'])==(ds,t,base)]
    d=[p['delta_pp'] for p in v]
    paired.append(dict(dataset=ds,task=t,baseline=base,n=len(v),k_mean=avg([p['k'] for p in v]),
                  baseline_pct=avg([p['baseline_f1'] for p in v]),stop_pct=avg([p['stop_f1'] for p in v]),
                  delta_pp=avg(d),sd_pp=sd(d),wins=sum(x>1e-8 for x in d),ties=sum(abs(x)<=1e-8 for x in d),
                  losses=sum(x< -1e-8 for x in d)))
detail=[dict(dataset=d,method=m,budget=sec,label=l,seeds=len(v),F1_pct=100*avg([a for a,b,c in v]),
             recall_pct=100*avg([b for a,b,c in v]),support_min=min(c for a,b,c in v),support_max=max(c for a,b,c in v))
        for (d,m,sec,l),v in sorted(classes.items())]
print(len(paths),'completed;',len(rows),'unique;',len(pairs),'matched')
if '--final' in sys.argv:
    assert not list(root.glob('runs/compare*/*/error.txt'))
    assert sum(r['method'] in natural for r in rows.values())==80
    assert len(pairs)==sum(r['method'] in natural and r['k']>0 for r in rows.values())
    assert len(summary)==24*4+4*(len(fixed)+len(natural)+1)+sum(r['method']=='FSNID5' for r in summary)
    assert sum(r['budget']=='5' and r['wall_s'] is not None for r in summary)==36
    assert len(paths)==500+sum(section(r)=='match' or r['method']=='FSNID5' for r in rows.values())
    assert sum(r['method']=='FSNID5' for r in rows.values())==sum(r['method']=='FSNID' and r['k']<=5 for r in rows.values())
wb=Workbook()
wb.remove(wb.active)
for i,(name,records) in enumerate([('main',[r for r in summary if r['budget'] in ('5','all','auto')]),
            ('paired',paired),('budgets',summary),('classwise',detail),('paired_seeds',pairs),('runs',raw)]):
    if not records:continue
    with (root/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
        wr=csv.DictWriter(f,fieldnames=list(records[0]))
        wr.writeheader()
        wr.writerows(records)
    ws=wb.create_sheet(name)
    ws.append(list(records[0]))
    for r in records:ws.append(list(r.values()))
    ws.freeze_panes='D2'
    table=Table(displayName='Data'+str(i),ref=ws.dimensions)
    table.tableStyleInfo=TableStyleInfo(name='TableStyleMedium2',showRowStripes=True)
    ws.add_table(table)
    for col in ws.columns:
        ws.column_dimensions[col[0].column_letter].width=min(62,max(13,max(len(str(c.value)) for c in col if not isinstance(c.value,float))+4))
        for c in col:
            if isinstance(c.value,float):c.number_format='0.0000'
wb.save(root/'comparison.xlsx')
