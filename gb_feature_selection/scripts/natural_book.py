"""Workbook from aggregate artifacts; run using Python with openpyxl."""
import hashlib,csv,json,statistics,collections,sys
from pathlib import Path
from openpyxl import Workbook,load_workbook
from openpyxl.styles import Alignment,PatternFill,Font
from openpyxl.utils import get_column_letter

path=Path(sys.argv[1])
audit=json.loads((path/'audit.json').read_text())
for f,h in audit['files'].items():
    assert hashlib.sha256((path/f).read_bytes()).hexdigest()==h
def read(name):
    with (path/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
book=Workbook()
book.remove(book.active)
def sheet(title,sub,cols,widths,records):
    sh=book.create_sheet(title)
    sh.sheet_view.showGridLines=False
    sh.freeze_panes='C5'
    n=len(cols)
    for i,text in enumerate([title,sub],1):
        sh.merge_cells(start_row=i,end_row=i,start_column=1,end_column=n)
        c=sh.cell(i,1,text)
        c.font=Font(name='Microsoft YaHei',bold=i==1,size=15 if i==1 else 10,color='FFFFFF' if i==1 else '123957')
        c.fill=PatternFill('solid',fgColor='133956' if i==1 else 'EDF4FA')
        c.alignment=Alignment(wrap_text=True,vertical='center',indent=1)
        sh.row_dimensions[i].height=36
    for i,w in enumerate(widths,1):sh.column_dimensions[get_column_letter(i)].width=w
    for idx,row in enumerate([cols]+records,4):
        assert len(row)==len(cols)
        own=any('(ours)' in str(v) for v in row)
        sh.row_dimensions[idx].height=24
        for j,v in enumerate(row,1):
            c=sh.cell(idx,j,v)
            if isinstance(v,float):c.number_format='0.0000'
            c.font=Font(name='Microsoft YaHei',size=10,bold=idx==4 or (own and j<=3),
                        color='FFFFFF' if idx==4 else '06604E' if own else '19364D')
            c.fill=PatternFill('solid',fgColor='255D7B' if idx==4 else 'DEF3E9' if own else 'F1F6FA' if idx%2 else 'FFFFFF')
            c.alignment=Alignment(indent=1,vertical='center')
    sh.auto_filter.ref=f'A4:{get_column_letter(n)}{4+len(records)}'
    sh.sheet_properties.pageSetUpPr.fitToPage=True
    sh.page_setup.orientation='landscape';sh.page_setup.fitToWidth=1;sh.page_setup.fitToHeight=0

names={'X':'X-IIoTID','Edge':'Edge-IIoTset','SFS':'SFS-GBC','GBDH':'GBDH-FS','GBNRS':'GBNRS','CMIM':'CMIM','MI':'Global MI',
       'V5':'V5 (ours)','geometry':'Geometry (ours)','valid_GB':'Validation GB (ours)','all':'全有效字段'}
def lab(x):return names.get(x,x)
def vals(r,keys):return [float(r[k]) if r[k] else None for k in keys.split()]
def compare(r):
    return [lab(r['ds']),lab(r['target']),lab(r['mode']),float(r['k']),r['min_k']+'–'+r['max_k'],
            *vals(r,'macro_f1 sd normal_far rare_recall delta_pp seconds_median'),int(r['wins']),int(r['ties'])]
data=read('comparison')
sheet('01 同字段数对照','每个区块由参考方法逐折确定 k，其他方法按相同 k 比较。差值单位为百分点，胜和平按五个种子统计。耗时仅为特征选择。',
      ['数据','预算来源','方法','平均 k','范围','Macro-F1','种子 SD','正常误报率','少数类召回','相对参考 Δ','中位秒数','胜','平'],
      [19,17,27,13,12,15,14,17,16,16,15,8,8],
      [compare(r) for ds in ('X','Edge') for target in ('SFS','GBDH','GBNRS') for mode in (target,'MI','CMIM','V5','geometry') for r in data if (r['ds'],r['target'],r['mode'])==(ds,target,mode)])
sheet('02 固定预算','此前五种子分组三折，独立展示。全有效字段仅为参照。没有把自然输出按列序截断或补齐。',['数据','分类器','方法','k','Macro-F1','种子 SD','误报率','少数类召回','Jaccard'],[19,14,27,10,17,15,15,17,14],
[[lab(r['ds']),r['model'],lab(r['mode']),r['k'],*vals(r,'macro_f1 sd normal_far rare_attack_macro_recall jaccard')] for r in read('fixed')])
times=read('times')
rows=[]
for ds in ('Edge','X'):
    for k in ('5','8','12'):
        for m in ('MI','CMIM','V5','geometry'):
            v=[float(r['seconds']) for r in times if (r['ds'],r['k'],r['mode'])==(ds,k,m)]
            rows.append([lab(ds),lab(m),int(k),len(v),statistics.median(v),min(v),max(v)])
sheet('03 选择耗时','同机单线程，排除输入准备、解释生成与下游训练。服务器并行执行不同折，绝对耗时受负载影响。',['数据','方法','k','折数','中位秒数','最短秒数','最长秒数'],[19,28,10,12,18,18,18],rows)
sheet('04 局部贡献','仅用开发区计算。贡献占比以决定最小增益的控制字段为条件，单组等同于无额外局部结构。',['数据','方法','种子','折','k','选择字段','控制字段','总增益 bit','组数','正贡献组','最大组贡献占比','贡献首组样本','前三类及数量'],[18,26,10,8,8,26,26,17,11,13,19,17,58],
[[lab(r['ds']),lab(r['mode']),int(r['seed']),int(r['fold']),int(r['k']),r['field'],r['control'],float(r['bits']),int(r['groups']),int(r['positive']),float(r['top_share']) if r['top_share'] else None,int(r['top_support']),r['classes']] for r in read('explanations')])
sheet('05 逐折结果','完整自然子集与同 k 比较。各区块的重复结果不能作为独立重复计数。',['数据','预算来源','方法','种子','折','k','Macro-F1','正常误报率','少数类召回','选择秒数','字段'],[18,17,28,11,8,8,16,17,18,17,115],
[[lab(r['ds']),lab(r['target']),lab(r['mode']),int(r['seed']),int(r['fold']),int(r['k']),*vals(r,'macro_f1 normal_far rare_recall selection_seconds'),r['fields']] for r in read('folds')])
sheet('06 口径说明','完整搜索采用全量数据规模适配参数。具体停止规则与适用边界见随附说明。',['方法','说明'],[28,123],[
['SFS-GBC','候选遍历至末尾。GC、ICC 与 ICD，确定性远点初始化，二均值最多 30 轮。'],
['GBDH-FS','作者的构球、重叠处理、散度超图和自然约简。最小分裂规模为训练记录 1%，θ=0.5。'],
['GBNRS','静态后向约简。过滤非纯球、试删、按纯度决定、通过后全量重构。若没有任何纯球则细化或撤销该次删除。'],
['解释边界','提供条件信息贡献的可复算说明，不能直接推断检测器因果解释或使用者理解程度。'],
['数据边界','两份全量数据均按五种子三折。原始字段数随折内常量剔除而变。未验证跨设备、跨时间泛化。']])
book.save(path/'comparison.xlsx')
assert len(load_workbook(path/'comparison.xlsx',read_only=True).worksheets)==6
