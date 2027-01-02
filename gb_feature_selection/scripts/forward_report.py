"""Paired comparisons on common registries and minority labels selected using training counts."""
import ast,csv,json,hashlib,itertools
from collections import defaultdict
from pathlib import Path
import numpy as np
from openpyxl import Workbook
from openpyxl.worksheet.table import Table,TableStyleInfo
from openpyxl.utils import get_column_letter

base=Path('verified/forward_Z8MWiwBX')
old=Path('verified/comparison_q3tI8D3T')
ref=Path('verified/holdout_20270101_212325')
select=base/'runs/forward_20270102_001702_2526345'
ev=base/'runs/forward_20270102_001734_2528242'
more=base/'runs/forward_20270102_001933_2533028'
def read(p):return json.loads(p.read_text(encoding='utf8'))
meta={d:read(ref/(d+'.json')) for d in ('Edge','X')}
variants=['Full','Raw','Check','Class','NoBIC']
natural=['GBDH','SFS','GBNRS','FSNID']
ks=[2,3,5,8,12]
rows={}
profiles=[]
details=[]
pairs=[]
paths={}
def put(d,s,t,m,k,fields,r,step=None):
    header=meta[d]['splits'][str(s)]
    assert header['cross_group_overlap']==0
    cm=np.array(r['cm'])
    counts=header['counts'][2]
    if t=='binary':counts=[counts[0],sum(counts[1:])]
    assert np.array_equal(cm.sum(1),counts) and len(set(fields))==k
    f=200*cm.diagonal()/(cm.sum(0)+cm.sum(1))
    rec=100*cm.diagonal()/cm.sum(1)
    assert abs(f.mean()-100*r['f1'])<1e-7
    assert abs(100*cm.trace()/cm.sum()-100*r['accuracy'])<1e-7
    rare=(np.argsort(header['counts'][0][1:],kind='stable')[:3]+1).tolist() if t=='multiclass' else []
    if step is None:step={}
    v=dict(dataset=d,task=t,method=m,k=k,seed=s,macro_F1=f.mean(),accuracy=100*r['accuracy'],balanced=rec.mean(),
           mcc=r['mcc'],rare_F1=f[rare].mean() if rare else None,rare_recall=rec[rare].mean() if rare else None,
           rare_labels=' | '.join(meta[d]['labels'][i] for i in rare),fields=' | '.join(fields),
           seconds=step.get('seconds',r.get('seconds')),cpu=step.get('cpu',r.get('cpu')),
           peak_MiB=step.get('rss',r.get('rss_kib',0)/1024 or None),balls=step.get('balls'),split_sha=header['sha256'])
    key=(d,t,s,m,k)
    if key in rows:assert np.isclose(rows[key]['macro_F1'],v['macro_F1'])
    rows[key]=v
    if t=='multiclass' and (k in ks or m in natural+['All']):
        for i,label in enumerate(meta[d]['labels']):
            details.append(dict(dataset=d,method=m,k=k,seed=s,label=label,rare=i in rare,support=counts[i],F1=f[i],recall=rec[i]))

def locked(p):
    r=read(p)
    f=p.parent/('lock_'+'_'.join(map(str,r['cols']))+'.json')
    assert all(r[key]==a for key,a in read(f).items())
    assert r['val']==max(r['validation']) and r['depth']==[20,None][r['validation'].index(r['val'])]
    return r

assert len(read(select/'done.json'))==50 and len(read(more/'done.json'))==20
for name,digest in read(ev/'frozen.json'):
    assert hashlib.sha256((select/name).read_bytes()).hexdigest()==digest
    a=read(select/name)
    d,s,v=a['ds'],a['seed'],a['variant']
    split=meta[d]['splits'][str(s)]
    assert a['split']==split['sha256'] and a['train_counts']==split['counts'][0]
    paths[d,s,v]=a
    for i,z in enumerate(a['steps']):
        profiles.append(dict(dataset=d,seed=s,method=v,round=i+1,field=z['field'],score=z['score'],parents=z['parents'],
                balls=z['balls'],seconds=z['seconds'],cpu=z['cpu'],peak_MiB=z['rss'],min_size=z['min_size'],
                rare_share=sum(z['class_bits'][j] for j in a['rare'])/z['score'],
                leading_class=meta[d]['labels'][np.argmax(z['class_bits'])]))
assert len(profiles)==600
completed=list(ev.glob('*/result.json'))
assert len(completed)==len(read(ev/'done.json'))
for p in completed:
    r=locked(p)
    d,s,k=r['ds'],r['seed'],len(r['cols'])
    for v,fields in r['uses']:
        a=paths[d,s,v]
        assert r['cols']==sorted(a['cols'][:k]) and fields==[z['field'] for z in a['steps'][:k]]
        put(d,s,'multiclass',v,k,fields,r,a['steps'][k-1])
assert len(rows)==250
geo=base/'runs/forward_20270102_002317_2545010'
assert len(read(geo/'done.json'))==10
for p in geo.glob('*/result.json'):
    a=read(p.parent/'path.json')
    d,s=a['ds'],a['seed']
    assert a['split']==meta[d]['splits'][str(s)]['sha256']
    assert a['cols'][0]==paths[d,s,'Full']['cols'][0]
    r=locked(p)
    assert sorted(a['cols'])==r['cols']
    put(d,s,'multiclass','Rebuild',5,[z['field'] for z in a['steps']],r,a['steps'][-1])
fact=base/'runs/forward_20270102_002537_2552211'
assert len(read(fact/'done.json'))==60
for p in fact.glob('*/path.json'):
    a=read(p)
    d,s,v,t=a['ds'],a['seed'],a['variant'],a['task']
    m='Rebuild' if v=='Full' else 'Rebuild-'+v
    assert a['split']==meta[d]['splits'][str(s)]['sha256']
    if t=='multiclass':
        assert a['cols'][0]==paths[d,s,v]['cols'][0]
        for i,z in enumerate(a['steps']):
            assert len(z['scores'])==paths[d,s,v]['d']-i and np.isclose(z['score'],max(z['scores'].values()))
            assert np.isclose(sum(z['class_bits']),z['score'])
            profiles.append(dict(dataset=d,seed=s,method=m,round=i+1,field=z['field'],score=z['score'],parents=z['parents'],
                balls=z['balls'],seconds=z['seconds'],cpu=z['cpu'],peak_MiB=z['rss'],min_size=z['min_size'],
                rare_share=sum(z['class_bits'][j] for j in paths[d,s,v]['rare'])/z['score'],
                leading_class=meta[d]['labels'][np.argmax(z['class_bits'])]))
    for f in p.parent.glob('k*.json'):
        r=locked(f)
        k=len(r['cols'])
        assert sorted(a['cols'][:k])==r['cols']
        put(d,s,t,m,k,[z['field'] for z in a['steps'][:k]],r,a['steps'][k-1])
assert len(rows)==350
for p in old.glob('runs/*/*/metrics.json'):
    a=read(p)
    d,s,m,t,k=a['ds'],a['seed'],a['method'],a['task'],a['k']
    if not k or (m not in natural and k not in ks):continue
    if t=='binary' and k!=5:continue
    put(d,s,t,m,k,a['fields'],a)
for a in csv.DictReader((ref/'results.csv').open()):
    d,s,t,m,k=a['dataset'],int(a['seed']),a['task'],a['method'].replace('P1-BIC','P1'),int(a['k'])
    if (d,t,s,m,k) in rows or (t=='binary' and k!=5 and m!='All'):continue
    put(d,s,t,m,k,ast.literal_eval(a['fields']),dict(f1=float(a['macro_f1']),cm=ast.literal_eval(a['cm']),
        accuracy=float(a['accuracy']),mcc=float(a['mcc'])))
for p in more.glob('*/path.json'):
    a=read(p)
    d,s,t=a['ds'],a['seed'],a['task']
    assert a['split']==meta[d]['splits'][str(s)]['sha256']
    for f in p.parent.glob('k*.json'):
        r=locked(f)
        k=len(r['cols'])
        assert r['cols']==sorted(a['cols'][:k])
        put(d,s,t,'Full',k,[z['field'] for z in a['steps'][:k]],r,a['steps'][k-1])
    if t!='multiclass':continue
    for m,k in a['budget'].items():
        actual=min(k,len(a['cols']))
        control=rows.get((d,t,s,m,k))
        candidate=rows.get((d,t,s,'Full',actual))
        if k:assert control and candidate
        pairs.append(dict(dataset=d,seed=s,method=m,target=k,actual=actual,
                status='empty' if not k else 'equal' if k==actual else 'early_stop',
                baseline=control['macro_F1'] if k else None,full=candidate['macro_F1'] if k else None,
                delta=candidate['macro_F1']-control['macro_F1'] if k==actual and k else None))
assert len(pairs)==40
groups=defaultdict(list)
for (d,t,s,m,k),r in sorted(rows.items()):
    if m in natural:budget='auto'
    elif m=='All':budget='all'
    elif k in ks:budget=str(k)
    else:continue
    groups[d,t,budget,m].append(r)
def avg(x):return float(np.mean(x)) if x and None not in x else None
def std(x):return float(np.std(x,ddof=1)) if len(x)>1 and None not in x else None
summary=[]
for (d,t,b,m),rr in groups.items():
    fields=[set(a['fields'].split(' | ')) for a in rr]
    js=[len(i&j)/len(i|j) for i,j in itertools.combinations(fields,2)]
    row=dict(dataset=d,task=t,method=m,budget=b,n=len(rr),mean_k=avg([v['k'] for v in rr]))
    for col in ('macro_F1','rare_F1','rare_recall','accuracy','balanced','mcc','seconds','cpu','balls'):
        vals=[a[col] for a in rr]
        row[col]=avg(vals)
        if col in ('macro_F1','rare_F1','rare_recall'):row[col+'_sd']=std(vals)
    row.update(Jaccard=avg(js),peak_MiB=max([v['peak_MiB'] or 0 for v in rr]) or None)
    summary.append(row)
    if m in variants:assert len(rr)==5
contrasts=[]
for d in meta:
    for k in ks:
        contrasts_k=[('Full','Stop'),('Full','CMIM'),('Full','mRMR'),('Full','Raw'),('Full','Class'),('Full','Check'),('Full','NoBIC'),('Class','Raw'),('Check','Raw'),('Rebuild','Full'),('Rebuild','Stop'),('Rebuild','mRMR')]
        if k==5:
            contrasts_k+=[('Rebuild','Rebuild-'+v) for v in variants if v!='Full']
            contrasts_k+=[('Rebuild-NoBIC',v) for v in ('Stop','CMIM','mRMR','Rebuild','Full')]
        for left,right in contrasts_k:
            aa,bb=[groups[d,'multiclass',str(k),m] for m in (left,right)]
            assert len(aa)==len(bb)==5 and [a['seed'] for a in aa]==[a['seed'] for a in bb]
            dif=[a['macro_F1']-b['macro_F1'] for a,b in zip(aa,bb)]
            contrasts.append(dict(dataset=d,k=k,left=left,right=right,delta=avg(dif),sd=std(dif),wins=sum(x>1e-8 for x in dif),
                ties=sum(abs(x)<=1e-8 for x in dif),losses=sum(x< -1e-8 for x in dif),
                identical=sum(set(a['fields'].split(' | '))==set(b['fields'].split(' | ')) for a,b in zip(aa,bb)),
                rare_delta=avg([a['rare_F1']-b['rare_F1'] for a,b in zip(aa,bb)])))
classgroups=defaultdict(list)
for r in details:
    if r['k']==5 and r['method'] not in natural:classgroups[r['dataset'],r['method'],r['label']].append(r)
classes=[dict(dataset=d,method=m,label=l,n=len(rr),minority_splits=sum(r['rare'] for r in rr),
            F1=avg([r['F1'] for r in rr]),recall=avg([r['recall'] for r in rr]),
            min_support=min(r['support'] for r in rr),max_support=max(r['support'] for r in rr)) for (d,m,l),rr in sorted(classgroups.items())]
wb=Workbook()
wb.remove(wb.active)
intro=wb.create_sheet('说明')
from openpyxl.styles import Font, PatternFill, Alignment
for i,(a,b) in enumerate([
    ('全程粒球前向选择','Edge-IIoTset 与 X-IIoTID · 冻结五种子整组留出 · 多分类为主'),
    ('main','五字段主表。n 为有效划分数。F1、召回、准确率用百分比，标准差为百分点。'),
    ('Full','根球开始，每轮保留获胜字段的局部细分。类别加权与可靠性校正同时启用。'),
    ('Rebuild','每次接纳字段后用原 P1-BIC 二均值树重建球。补充几何消融。'),
    ('Rebuild-NoBIC','探索性候选。仅去掉试分惩罚，保留重建阶段 BIC。未用独立新数据确认。'),
    ('Raw / Class / Check','经验增益 / 仅类别加权 / 仅可靠性校正。带 Rebuild 前缀代表逐轮重建。'),
    ('Stop / P1','历史 CMIM 前缀方法，仅作对照。首轮到末轮的新方法均无 CMIM 预排序。'),
    ('rare_F1 / rare_recall','每次训练集数量最少的三个攻击类，在独立测试集上计算三类等权平均。'),
    ('ablation','同划分左列方法减右列方法。identical 为同一字段集合的种子数。'),
    ('budgets','含扩展预算、二分类和自然停止。自动方法仅汇总非空分类结果，空集见 natural。'),
    ('classes / class_seeds.csv','五字段逐类均值 / 各预算逐种子类别明细。'),
    ('natural','对手自动选择的字段数与 Full 的比较。early_stop 未配齐字段，empty 无法分类。'),
    ('steps / seeds','每轮选列与贡献 / 各种子实际字段和测试结果。秒数为累计选择成本，峰值 RSS 包括数据准备。'),
    ('FSNID5','历史短训练删除路径诊断，两份数据各 4 次，不能当成充分训练的 FSNID。'),
    ('使用边界','描述性消融，同一数据多次划分。依据测试结果识别的候选须在新数据上独立验证。')
],1):
    intro.append([a,b])
    intro.row_dimensions[i].height=33
    for cell in intro[i]:
        cell.fill=PatternFill('solid',fgColor='134762' if i==1 else ('E4F1F5' if i%2==0 else 'F6FAFC'))
        cell.font=Font(name='Microsoft YaHei',size=11,bold=i==1 or cell.column==1,color='FFFFFF' if i==1 else '143A50')
        cell.alignment=Alignment(vertical='center',wrap_text=True)
intro.column_dimensions['A'].width=31
intro.column_dimensions['B'].width=104
intro.sheet_view.showGridLines=False
for i,(name,records) in enumerate([('main',[r for r in summary if r['budget']=='5' and r['task']=='multiclass']),
            ('ablation',contrasts),('budgets',summary),('classes',classes),('natural',pairs),('steps',profiles),('seeds',list(rows.values())),('class_seeds',details)]):
    with (base/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    if name=='class_seeds':continue
    ws=wb.create_sheet(name)
    ws.append(list(records[0]))
    for a in records:ws.append([float(v) if isinstance(v,np.floating) else v for v in a.values()])
    ws.freeze_panes='D2'
    table=Table(displayName='Forward'+str(i),ref=ws.dimensions)
    table.tableStyleInfo=TableStyleInfo(name='TableStyleMedium2',showRowStripes=True)
    ws.add_table(table)
    for j,col in enumerate(ws.columns,1):
        ws.column_dimensions[get_column_letter(j)].width=min(55,max(13,max(len(str(c.value)) for c in col if not isinstance(c.value,float))+4))
        for c in col:
            if isinstance(c.value,float):c.number_format='0.0000'
wb.save(base/'forward.xlsx')
print(len(rows),'rows',len(completed),'unique main fits',len(profiles),'rounds',len(pairs),'natural comparisons')
