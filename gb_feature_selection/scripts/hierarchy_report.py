"""Verify held-out metrics and compare common subsets within each task."""
from pathlib import Path
import csv,sys,json,statistics as st,itertools
import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Alignment,PatternFill,Font
from openpyxl.worksheet.table import Table,TableStyleInfo
from openpyxl.utils import get_column_letter
root=Path(sys.argv[1])
dest=Path(sys.argv[2])
dest.mkdir(exist_ok=True)
seeds=[42,123,2024,3407,7777]
def read(p):return json.loads(p.read_text())
def avg(a):return st.mean(a)
def jac(a,b):return len(set(a)&set(b))/len(set(a)|set(b))
def audit(p,trues):
    r=read(p/'result.json')
    assert read(p/'lock.json')=={k:r[k] for k in ('depth','validation')}
    assert r['depth']==[20,None][np.argmax(r['validation'])]
    cm=np.array(r['cm'])
    assert np.array_equal(cm.sum(1),trues)
    f=200*cm.diagonal()/(cm.sum(1)+cm.sum(0))
    assert np.isclose(f.mean(),r['F1'])
    return float(f.mean()),cm
rows=[]
summary=[]
all_steps=[]
paired=[]
detail=[]
validation=[]
for d in sys.argv[3:]:
    meta=read(Path('verified/holdout_20270101_212325')/(d+'.json'))
    for s in seeds:
        p=root/'evaluation'/f'{d}_{s}'
        assert read(p/'done.json')
        plan=read(p/'plan.json')
        path=read(root/'paths'/f'{d}_{s}.json')
        expected=meta['splits'][str(s)]
        assert plan['split']==path['split']==expected['sha256'] and not expected['cross_group_overlap']
        n=expected['counts'][2]
        actual={'B':[n[0],sum(n[1:])],'M':n,'T':n[1:]}
        check=audit(p/'check',n)[1]
        old=Path('verified/paired_tasks_20270102')/f'{d}_{s}'
        prior,=[r for r in map(read,old.glob('*/result.json')) if 'M' in r['methods'] and r['task']=='M']
        assert np.array_equal(check,prior['cm'])
        h=path['paths']['H']
        assert len(h['cols'])==len(set(h['cols']))
        for j,a in enumerate(h['steps']):
            det,typ,val=a['scores'][a['field']]
            assert a['field']==plan['names'][h['cols'][j]]
            assert len(a['scores'])==len(plan['names'])-j
            assert np.allclose([det,typ],[sum(x) for x in a['components']])
            assert np.isclose(val,(det+typ)/2) and np.isclose(val,max(x[2] for x in a['scores'].values()))
            all_steps.append(dict(dataset=d,seed=s,step=j+1,field=a['field'],D=det,T=typ,score=val,
                                  parents=a['parents'],balls=a['balls'],detection_winner=max(a['scores'],key=lambda x:a['scores'][x][0]),
                                  type_winner=max(a['scores'],key=lambda x:a['scores'][x][1])))
        work={}
        tasks=[(p/i_name,item) for i_name,item in ((str(i),v) for i,v in enumerate(plan['items']))]
        extra=root/'secondary'/p.name
        if extra.is_dir():
            add=read(extra/'plan.json')
            assert add['split']==expected['sha256']
            tasks.extend((extra/str(i),item) for i,item in enumerate(add['items']))
        for directory,item in tasks:
            t=item['target']
            k=len(item['cols'])
            if item['cached']:
                f,origin=item['cached']
                cm=None
            else:
                f,cm=audit(directory,actual[t])
                origin='fit'
            for m in item['methods']:
                r=work.setdefault((m,k),dict(dataset=d,seed=s,method=m,k=k,fields=' | '.join(plan['names'][j] for j in item['cols'])))
                assert r['fields']==' | '.join(plan['names'][j] for j in item['cols']) and t not in r
                r[t]=f
                r[t+'_source']=origin
                if t=='T':
                    assert cm is not None
                    f1=200*cm.diagonal()/(cm.sum(1)+cm.sum(0))
                    rare=np.argsort(np.asarray(expected['counts'][0][1:]),kind='stable')[:3]
                    r['T_rare']=float(f1[rare].mean())
                    for z,cls in enumerate(meta['labels'][1:]):
                        detail.append(dict(dataset=d,seed=s,method=m,k=k,label=cls,rare=bool(z in rare),support=n[z+1],
                                           F1=float(f1[z]),recall=100*float(cm[z,z])/n[z+1]))
        for (m,k),r in work.items():
            assert 'B' in r and 'M' in r and ('T' in r)==(k==5 or extra.is_dir())
            assert len(set(r['fields'].split(' | ')))==k
            r['J_vs_H']=jac(r['fields'].split(' | '),work['H',k]['fields'].split(' | '))
            rows.append(r)
        validation.append(dict(dataset=d,seed=s,sha256=plan['split'],unique_fits=sum(not i['cached'] for _,i in tasks),
                               cached=sum(bool(i['cached']) for i in plan['items']),replay=True))
    for m,k in sorted(set((a['method'],a['k']) for a in rows if a['dataset']==d)):
        rr=[a for a in rows if a['dataset']==d and a['method']==m and a['k']==k]
        assert [a['seed'] for a in rr]==seeds
        h=[a for a in rows if a['dataset']==d and a['method']=='H' and a['k']==k]
        a=dict(dataset=d,method=m,k=k)
        for t in ['B','M','T','T_rare']:
            v=[r[t] for r in rr if t in r]
            a[t]=avg(v) if v else None
            a[t+'_sd']=st.stdev(v) if v else None
        a['stability']=avg([jac(l['fields'].split(' | '),r['fields'].split(' | ')) for l,r in itertools.combinations(rr,2)])
        a['J_vs_H']=avg([r['J_vs_H'] for r in rr])
        summary.append(a)
        comp=dict(dataset=d,baseline=m,k=k,identical=sum(r['J_vs_H']==1 for r in rr))
        for t in ['B','M','T','T_rare']:
            v=[b[t]-r[t] for b,r in zip(h,rr) if t in r]
            comp['delta_'+t]=avg(v) if v else None
            comp['wins_'+t]=sum(x>1e-8 for x in v) if v else None
            comp['ties_'+t]=sum(abs(x)<1e-8 for x in v) if v else None
        paired.append(comp)
for a in summary:
    def dominates(r,axes):
        return all(r[x]>=a[x]-1e-8 for x in axes) and any(r[x]>a[x]+1e-8 for x in axes)
    same=[b for b in summary if b['dataset']==a['dataset'] and b['k']==a['k']]
    a['better_BM']=' | '.join(b['method'] for b in same if dominates(b,'BM'))
    a['better_BT']=' | '.join(b['method'] for b in same if dominates(b,'BT')) if a['T'] is not None else None
wb=Workbook()
ws=wb.active
ws.title='说明'
for j,(a,b) in enumerate([
('同一组字段，两种能力','每个方法在每个划分选出一套字段，使用完全相同的列分别训练各任务分类器。均值及样本标准差为百分数。'),
('B / M / T','B 是正常与攻击二分类。M 含正常及所有攻击类别。T 仅在真实攻击样本中训练和测试细分类，代表已知是攻击时的辨别能力。'),
('H / M / B（方法）','H 为层次化粒球方案。方法 M 和 B 为原 Rebuild-NoBIC 分别用多分类、二分类标签选列。CMIM-B 用二分类选列。其他对照用多分类选列。'),
('T_rare','各训练集最少的三个攻击类的攻击子任务平均 F1。T 与 T_rare 假定已知是攻击，无法直接代表真实级联检测率。'),
('better_BM / better_BT','同预算均值中两项均不低且至少一项更高的对照。空白不能证明不存在更优子集。'),
('paired','层次化 H 减去同预算对照的逐划分差值再取平均。identical 为两种方法选出完全相同字段的次数。'),
('steps','每轮入选字段及两项训练贡献，D 和 T 是局部评分，非测试 F1。'),
('seeds / audit','各划分字段、指标与来源。fit 是本轮拟合，其余为同划分同字段同任务冻结记录。audit 记录匹配次数和重跑检查。')],1):
    ws.append([a,b]);ws.row_dimensions[j].height=43
    for cell in ws[j]:
        cell.font=Font(name='Microsoft YaHei',bold=cell.column==1,color='FFFFFF' if j==1 else '12384D')
        cell.fill=PatternFill('solid',fgColor='145670' if j==1 else 'E5F1F5')
        cell.alignment=Alignment(wrap_text=True,vertical='center')
ws.column_dimensions['A'].width=30;ws.column_dimensions['B'].width=106
for i,(name,data) in enumerate([('main',[a for a in summary if a['k']==5]),('budgets',summary),('paired',paired),
        ('steps',all_steps),('seeds',rows),('attack_classes',detail),('audit',validation)]):
    columns=list(dict.fromkeys(k for r in data for k in r))
    with (dest/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=columns);w.writeheader();w.writerows(data)
    ws=wb.create_sheet(name);ws.append(columns)
    for r in data:ws.append([r.get(c) for c in columns])
    ws.freeze_panes='D2'
    tb=Table(displayName='Results'+str(i),ref=ws.dimensions)
    tb.tableStyleInfo=TableStyleInfo(name='TableStyleMedium2',showRowStripes=True)
    ws.add_table(tb)
    for j,col in enumerate(ws.columns,1):
        ws.column_dimensions[get_column_letter(j)].width=min(58,max(12,3+max(len(str(c.value)) for c in col if not isinstance(c.value,float))))
        for c in col:
            if isinstance(c.value,float):c.number_format='0.000'
wb.save(dest/'hierarchy.xlsx')
print(len(rows),'field sets',len(all_steps),'steps',len(validation),'replays',sum(a['unique_fits'] for a in validation),'new fits')
