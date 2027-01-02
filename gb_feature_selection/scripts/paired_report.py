"""Group-paired crossover and per-attack diagnostics. Rates in percent."""
from collections import defaultdict
from pathlib import Path
import numpy as np, csv, json, sys, itertools
from openpyxl import Workbook
from openpyxl.worksheet.table import Table,TableStyleInfo
from openpyxl.styles import Font,PatternFill,Alignment
from openpyxl.utils import get_column_letter
root=Path(sys.argv[1])
def read(p):return json.loads(p.read_text())
def mean(x):return float(np.mean(x))
def sd(x):return float(np.std(x,ddof=1))
def jac(a,b):return len(set(a)&set(b))/len(set(a)|set(b))
def fields(r):return r['fields'].split(' | ')
def binary_rates(cm):
    cm=np.array(cm)
    return 100*cm[0,1]/cm[0].sum(),100*cm[1,1]/cm[1].sum()
methods=['MI','CMIM','mRMR','JMI','Fisher','ReliefF','RF','P1','Stop','Full','Rebuild','Rebuild-NoBIC','All']
old=list(csv.DictReader(Path('verified/forward_Z8MWiwBX/seeds.csv').open(encoding='utf-8-sig')))
prior={(r['dataset'],int(r['seed']),r['task'],r['method']):r for r in old if r['k']=='5' or r['method']=='All'}
raw=[];pairs=[];labels=[];summary=[];contrib=[];compare=[];checks=[]
seeds=[42,123,2024,3407,7777]
for d in sys.argv[2:]:
    meta=read(Path('verified/holdout_20270101_212325')/(d+'.json'))
    for s in seeds:
        p=root/f'{d}_{s}'
        plan=read(p/'frozen.json')
        split=meta['splits'][str(s)]
        assert split['sha256']==plan['split'] and split['cross_group_overlap']==0
        counts=np.array(split['counts'][2])
        train=np.array(split['counts'][0])
        rare=np.argsort(train[1:],kind='stable')[:3]+1
        scores={}
        test={}
        assert len(read(p/'done.json'))==len(list(p.glob('*/result.json')))
        for path in p.glob('*/result.json'):
            r=read(path)
            lock,=path.parent.glob('lock_*.json')
            assert all(r[k]==v for k,v in read(lock).items())
            assert r['val']==max(r['validation']) and r['depth']==[20,None][r['validation'].index(r['val'])]
            task=r['task']
            cm=np.array(r['cm'])
            assert np.array_equal(cm.sum(1),counts if task=='M' else [counts[0],sum(counts[1:])])
            f=200*cm.diagonal()/(cm.sum(0)+cm.sum(1))
            rec=100*cm.diagonal()/cm.sum(1)
            assert np.isclose(mean(f),100*r['f1'])
            for src in r['methods']:
                assert plan['choices'][src]==r['cols']
                x=read(p/(src+'.json'))
                assert sorted(x['cols'])==r['cols']
                scores[src,task]=mean(f)
                test[src,task]=r
                raw.append(dict(dataset=d,seed=s,source=src,target=task,F1=mean(f),accuracy=100*r['accuracy'],
                      mcc=r['mcc'],balanced=mean(rec),rare_F1=mean(f[rare]) if task=='M' else None,
                      rare_recall=mean(rec[rare]) if task=='M' else None,attack_recall=rec[1] if task=='B' else None,
                      false_alarm=100-rec[0] if task=='B' else None,fields=' | '.join(x['fields']),split=plan['split']))
        assert len(scores)==7
        checks.append(test['M','M']['exact_replay'])
        for source in ('B','M','unweighted','unchecked','raw'):
            cm=np.array(test[source,'M']['cm'])
            sel=read(p/(source+'.json'))
            if source in ('B','M'):
                detected=test[source,'B']['detected']
                assert sum(detected[1:])==test[source,'B']['cm'][1][1] and detected[0]==test[source,'B']['cm'][0][1]
            for i,label in enumerate(meta['labels'][1:],1):
                labels.append(dict(dataset=d,seed=s,source=source,label=label,minority=bool(i in rare),
                    support=int(counts[i]),binary_detect=100*detected[i]/counts[i] if source in ('B','M') else None,
                    multi_correct=100*cm[i,i]/counts[i],as_normal=100*cm[i,0]/counts[i],
                    as_other_attack=100*(counts[i]-cm[i,i]-cm[i,0])/counts[i],
                    F1=200*cm[i,i]/(counts[i]+cm[:,i].sum()),false_positives=int(cm[:,i].sum()-cm[i,i])))
            if source=='M':
                for j,a in enumerate(sel['steps']):
                    bits=np.array(a['class_bits'])
                    assert np.isclose(sum(bits),a['score'])
                    for i in rare:
                        contrib.append(dict(dataset=d,seed=s,step=j+1,field=a['field'],label=meta['labels'][i],
                          train_count=int(train[i]),train_pct=100*train[i]/train.sum(),
                          weight_ratio=.5+.5*train.sum()/(len(train)*train[i]),
                          contribution_pct=100*bits[i]/a['score'],score=a['score']))
        b,m=plan['choices']['B'],plan['choices']['M']
        db=scores['M','B']-scores['B','B']
        dm=scores['M','M']-scores['B','M']
        pairs.append(dict(dataset=d,seed=s,B_to_B=scores['B','B'],M_to_B=scores['M','B'],B_to_M=scores['B','M'],M_to_M=scores['M','M'],
            delta_B=db,delta_M=dm,opposite=bool(db*dm< -1e-10),overlap=jac(b,m),
            shared=' | '.join(plan['names'][i] for i in sorted(set(b)&set(m))),
            B_only=' | '.join(plan['names'][i] for i in sorted(set(b)-set(m))),
            M_only=' | '.join(plan['names'][i] for i in sorted(set(m)-set(b)))))
        for t,task in [('B','binary'),('M','multiclass')]:
            prior[d,s,task,'Rebuild-NoBIC']=dict(macro_F1=scores[t,t],fields=' | '.join(read(p/(t+'.json'))['fields']),split_sha=plan['split'])
    for method in methods:
        q=dict(dataset=d,method=method)
        for task,t in [('binary','B'),('multiclass','M')]:
            rr=[prior[d,s,task,method] for s in seeds]
            assert all(r['split_sha']==meta['splits'][str(s)]['sha256'] for r,s in zip(rr,seeds))
            vals=[float(r['macro_F1']) for r in rr]
            q[t]=mean(vals)
            q[t+'_sd']=sd(vals)
            q[t+'_J']=mean([jac(fields(a),fields(b)) for a,b in itertools.combinations(rr,2)])
        q['cross_J']=mean([jac(fields(prior[d,s,'binary',method]),fields(prior[d,s,'multiclass',method])) for s in seeds])
        compare.append(q)
    for source,target in [('B','B'),('M','B'),('B','M'),('M','M'),('raw','M'),('unweighted','M'),('unchecked','M')]:
        rr=[r for r in raw if r['dataset']==d and r['source']==source and r['target']==target]
        assert len(rr)==5
        q=dict(dataset=d,source=source,target=target)
        for col in ('F1','rare_F1','rare_recall','false_alarm','attack_recall'):
            x=[r[col] for r in rr]
            q[col]=mean(x) if None not in x else None
            q[col+'_sd']=sd(x) if None not in x else None
        summary.append(q)
assert all(checks),checks
deletes=[]
if 'Edge' in sys.argv[2:]:
    for s in seeds:
        p=root/f'Edge_{s}'
        plan=read(p/'frozen.json')
        cols=plan['choices']['M']
        true=read(Path('verified/holdout_20270101_212325/Edge.json'))
        split=true['splits'][str(s)]
        for j in cols:
            dest=root/'edge_delete'/f'{s}_{j}'
            r=read(dest/'result.json')
            assert r['cols']==[c for c in cols if c!=j]
            assert np.array_equal(np.array(r['cm']).sum(1),split['counts'][2])
            lock,=dest.glob('lock_*.json')
            assert all(r[k]==v for k,v in read(lock).items()) and r['val']==max(r['validation'])
    for a in csv.DictReader((root/'edge_delete.csv').open(encoding='utf-8-sig')):
        deletes.append({k:(float(v) if k!='dropped' else v) for k,v in a.items()})
    assert len(deletes)==25
classes=[]
for d,src,l in sorted(set((r['dataset'],r['source'],r['label']) for r in labels)):
    rr=[r for r in labels if (r['dataset'],r['source'],r['label'])==(d,src,l)]
    q=dict(dataset=d,source=src,label=l,minority_count=sum(r['minority'] for r in rr),min_n=min(r['support'] for r in rr),max_n=max(r['support'] for r in rr))
    for col in ('binary_detect','multi_correct','as_normal','as_other_attack','F1'):
        q[col]=mean([r[col] for r in rr]) if rr[0][col]!=None else None
    classes.append(q)
wb=Workbook()
ws=wb.active
ws.title='说明'
for i,(a,b) in enumerate([
    ('配对实验','五字段 · 相同分组划分 · 同一 RF 协议 · 全部比率以百分数表示，Jaccard 用 0–1。'),
    ('B / M','B 是正常与攻击二分类，M 是攻击细类与正常的多分类。source 为选列时的标签，target 为重新训练分类器时的标签。'),
    ('comparison','同任务选列和训练。B_J、M_J 为跨种子稳定性。cross_J 为同一划分两任务的字段重合度。All 是全字段参照。'),
    ('summary','raw 两项均关闭，unweighted 仅可靠性，unchecked 仅类别加权，M 两项均开。都保留正式重建 BIC。'),
    ('paired','保持目标任务不变，改用多分类监督选列。delta_B 与 delta_M 分别为两个任务的变化（百分点）。opposite 仅标记方向相反。'),
    ('classes','binary_detect 为被二分类器报为攻击的比例。后三项给出多分类中正确、误判正常、误判其他攻击的比例。'),
    ('contribution','每轮选中字段的类别贡献占比。训练内局部贡献与最终分类器的重要性不是同一个量。'),
    ('edge_delete','事后实验。每次删除多分类入选五列中的一列，重新训练其余四列。loss 为原五列减四列的分数，正值代表删除后下降。'),
    ('少数类','各训练集样本最少的三个攻击类，按类、按种子等权平均。固定预算，未经独立外部数据确认。'),
    ('核验','本地补跑。输入、保留行、数值表、标签、分组和划分校验通过。多分类重跑逐项核对原 a100 混淆矩阵。')],1):
    ws.append([a,b])
    ws.row_dimensions[i].height=40
    for c in ws[i]:
        c.fill=PatternFill('solid',fgColor='134762' if i==1 else 'E4F1F5')
        c.font=Font(name='Microsoft YaHei',bold=c.column==1,color='FFFFFF' if i==1 else '153957')
        c.alignment=Alignment(vertical='center',wrap_text=True)
ws.column_dimensions['A'].width=23
ws.column_dimensions['B'].width=103
for i,(name,data) in enumerate([('comparison',compare),('summary',summary),('paired',pairs),('classes',classes),('contribution',contrib),('runs',raw),('per_class',labels),('edge_delete',deletes)]):
    if not data:continue
    if name!='edge_delete':
        with (root/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    ws=wb.create_sheet(name);ws.append(list(data[0]))
    for r in data:ws.append(list(r.values()))
    ws.freeze_panes='D2'
    tb=Table(displayName='Pair'+str(i),ref=ws.dimensions)
    tb.tableStyleInfo=TableStyleInfo(name='TableStyleMedium2',showRowStripes=True)
    ws.add_table(tb)
    for j,col in enumerate(ws.columns,1):
        ws.column_dimensions[get_column_letter(j)].width=max(13,min(65,max(len(str(c.value)) for c in col if not isinstance(c.value,float))+4))
        for c in col:
            if isinstance(c.value,float):c.number_format='0.000'
wb.save(root/'paired.xlsx')
print(len(raw),'rows',sum(checks),'replays',len(contrib),'class contributions')
