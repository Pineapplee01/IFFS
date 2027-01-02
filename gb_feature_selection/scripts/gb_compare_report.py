"""Audit matched folds and export multi-protocol scorecards. Run from gb_feature_selection."""
from pathlib import Path
import json,hashlib,collections
import numpy as np
import pandas as pd
from openpyxl import Workbook,load_workbook
from openpyxl.styles import Font,PatternFill,Alignment
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.table import Table,TableStyleInfo
from openpyxl.formatting.rule import DataBarRule
from openpyxl.worksheet.dimensions import ColumnDimension
P=Path('verified/safe_full')
D=Path('verified/gb_matched')
A={'MI':'Global MI','CMIM':'CMIM','V5':'GB-LCG V5 (ours)','geometry':'GB-LCG Geometry (ours)',
   'valid_GB':'Validation GB (ours)','all':'All fields','SFS5':'SFS-GBC · accepted@5','SFSlite':'SFS-GBC · single start@5',
   'GBDH8':'GBDH-FS · coarse@8','GBDH5':'GBDH-FS · coarse@5','GBDH':'GBDH-FS · coarse natural','GBNRSproj':'GBNRS · projection@5',
   'mRMR':'mRMR (MID)','JMI':'JMI'}
for p,h in json.loads((P/'checks.json').read_text())['hashes'].items():
    assert hashlib.sha256((P/p).read_bytes()).hexdigest()==h
s=pd.read_csv(P/'scores.csv')
r=s[(s.model=='RF')&(s.protocol=='cv3')&s.k.isin(['5','all'])].copy()
a=pd.read_csv(P/'splits.csv')
rows=[];checks=[]
for f in sorted(D.glob('*.json')):
    x=json.loads(f.read_text())
    ix=a[(a.ds==x['ds'])&(a.seed==x['seed'])&(a.fold==x['fold'])]
    assert set(ix.sha256)=={x['sha256']} and ix[ix.partition=='test'].n.item()==x['test']
    assert ix.n.sum()==x['test']+x['train']
    if x['method']=='recheck':
        checks.append(abs(x['macro_f1']-x['details']['expected']))
        continue
    x['fields']='|'.join(x['fields'])
    x['mode']=x.pop('method')
    x['details']=json.dumps(x['details'])
    rows.append(x)
assert len(checks)==6 and max(checks)<1e-8,checks
new=pd.DataFrame(rows)
assert not new.duplicated(['ds','seed','fold','mode']).any()
assert set(new.ds)=={'X','Edge'}
for (ds,method),b in new.groupby(['ds','mode']):
    expected=15 if ds=='Edge' and method!='SFSlite' else 3
    assert len(b)==expected,(ds,method,len(b))
    assert b.groupby('seed').fold.nunique().eq(3).all()
assert set(new['mode'])=={'GBNRSproj','SFS5','SFSlite','GBDH8','GBDH5','GBDH','mRMR','JMI'}
assert new[~new['mode'].isin(['GBDH','GBDH8'])].k.eq(5).all()
assert new[new['mode']=='GBDH8'].k.eq(8).all()
for _,part in new.groupby(['ds','seed','fold']):
    order=part[part['mode']=='GBDH'].fields.item().split('|')
    for k in (5,8):
        assert part[part['mode']=='GBDH'+str(k)].fields.item().split('|')==order[:k]
new.to_csv(D/'results.csv',index=False)
df=pd.concat([r,new],ignore_index=True)
df['method']=df['mode'].map(A)
metrics=['macro_f1','normal_far','rare_attack_macro_recall','attack_recall']
def summary(q):
    out=[]
    for (ds,method),b in q.groupby(['ds','method']):
        byseed=b.groupby('seed')[metrics].mean()
        ks=sorted(b.k.astype(str).unique(),key=lambda k:100 if k=='all' else int(k))
        out.append([ds,method,len(b),ks[0] if len(ks)==1 else ks[0]+'–'+ks[-1],*byseed.mean().tolist(),
                    byseed.macro_f1.std() if len(byseed)>1 else None])
    return pd.DataFrame(out,columns=['数据','方法','折数','字段数','Macro-F1','正常误报率','少数类召回','攻击召回','种子间SD'])
extra8=s[(s.model=='RF')&(s.protocol=='cv3')&(s.k=='8')&((s.ds=='Edge') | (s.seed==42))].copy()
extra8['method']=extra8['mode'].map(A)
eight=summary(pd.concat([extra8,df[df['mode']=='GBDH8']]))
eight.to_csv(D/'eight.csv',index=False)
main=summary(df[(df.seed==42)&(df['mode']!='GBDH8')])
edge=summary(df[(df.ds=='Edge') & (~df['mode'].isin(['SFSlite','GBDH8']))])
main.to_csv(D/'matched42.csv',index=False)
edge.to_csv(D/'edge15.csv',index=False)
print(main.round(5).to_string(index=False));print(edge.round(5).to_string(index=False))
book=Workbook();book.remove(book.active)
def sheet(title,subtitle,data,widths):
    ws=book.create_sheet(title)
    ws.sheet_view.showGridLines=False
    ws.freeze_panes='C5'
    ws.merge_cells(start_row=1,start_column=1,end_row=1,end_column=len(widths))
    ws.merge_cells(start_row=2,start_column=1,end_row=2,end_column=len(widths))
    for i,txt,sz,fill in [(1,title,16,'163550'),(2,subtitle,10,'E3EFF6')]:
        c=ws.cell(i,1,txt);c.font=Font(name='Microsoft YaHei',bold=i==1,size=sz,color='FFFFFF' if i==1 else '21435C')
        c.fill=PatternFill('solid',fgColor=fill);c.alignment=Alignment(vertical='center',indent=1,wrap_text=True)
        ws.row_dimensions[i].height=36
    for j,w in enumerate(widths,1):ws.column_dimensions[get_column_letter(j)].width=w
    for i,row in enumerate([data.columns.tolist()]+data.values.tolist(),4):
        ours=any('(ours)' in str(s) for s in row)
        ws.row_dimensions[i].height=22
        for j,v in enumerate(row,1):
            c=ws.cell(i,j,None if pd.isna(v) else v)
            c.font=Font(name='Microsoft YaHei',bold=i==4 or (ours and j<=3),size=10,color='FFFFFF' if i==4 else '096853' if ours else '20384B')
            c.fill=PatternFill('solid',fgColor='245777' if i==4 else 'DFF4EB' if ours else 'F1F6FA' if i%2 else 'FFFFFF')
            c.alignment=Alignment(vertical='center',indent=1)
            if isinstance(v,float):c.number_format='0.0000'
    ws.auto_filter.ref=f'A4:{get_column_letter(len(widths))}{len(data)+4}'
    ws.sheet_properties.pageSetUpPr.fitToPage=True
    ws.page_setup.fitToWidth=1;ws.page_setup.fitToHeight=0;ws.page_setup.orientation='landscape'
width=[11,32,10,12,16,16,17,15,15]
sheet('01 同划分对照','种子 42 · 三折等权均值 · RF 64 树 · 绿色为 ours。natural 及 All 不参与五字段排名，projection 为诊断。',main,width)
sheet('02 Edge 五种子','五种子各三折 · SD 按种子均值计算。X 新增对照仅种子 42，不与其他四个种子混算。',edge,width)
sheet('03 八字段对照','Edge 15 折、X 3 折。GBDH-FS 按其自然约简顺序截取前八个字段，沿用同一组超参数。',eight,width)
orig=pd.read_csv(P/'summary.csv')
orig['mode']=orig['mode'].map(A)
sheet('04 历史完整协议','两数据集原五种子结果。cv3 与 holdout 分开读。MLP 和 XGB 只报告五字段及全部字段。',orig[['ds','protocol','model','mode','k','macro_f1','normal_far','rare_attack_macro_recall','sd','jaccard']],[10,14,12,31,9,15,16,30,14,14])
sheet('05 逐折核查','新增方法及同期基线。可按数据、种子、折筛选。同集合对应同一分类器配置。',df[['ds','seed','fold','method','k',*metrics,'fields']],[10,12,10,32,10,15,18,30,18,100])
sheet('06 留出补充','70/10/20 对照 · k 由验证集选定的行不能与 k=5 直接排名。',pd.read_csv(P/'controls.csv')[['ds','seed','method','budget','macro_f1','normal_far','fields']],[10,12,24,13,18,17,110])
sheet('07 方法说明','本次为本地全量补充，使用已有原始文件，按 SHA-256 逐折校验。',pd.DataFrame([
 ['SFS-GBC','排序区间求和加速 GC，使用作者 ICC/ICD 接纳规则，取前五个接纳项，未跑完整自然基数。'],
 ['SFS 单起点','保持两阶段和 ICC/ICD 评价，二均值改为单次确定性远点初始化，最多 30 轮。'],
 ['GBDH-FS','使用作者代码。最小分裂样本数设为训练规模的 5%，θ=0.5，显著粗于作者示例，另报自然基数。'],
 ['GBNRS','使用作者重划分代码，保留混合球，一次删列按纯度损失取前五；不是原生递归约简或 GBCFS。'],
 ['mRMR / JMI','与 ours 共用训练折分箱码。mRMR 用差值，JMI 累加候选与各已选字段的联合互信息。'],
 ['V5 / Geometry','前者按纯度增益停止，后者按几何和规模停止。valid_GB 由验证集决定使用哪条路径。'],
 ['边界','五个种子共享样本。分组不保证跨设备和跨时间独立。未新增 ReliefF、原生 GBNRS 或自然基数 SFS。']
],columns=['方法','阅读说明']),[30,118])
book.save(D/'comparison.xlsx')
assert len(load_workbook(D/'comparison.xlsx',read_only=True).worksheets)==7
