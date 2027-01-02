"""Offline audit of holdout exports. Never selects models or budgets."""
import ast
import csv
from itertools import combinations
import json
from pathlib import Path
import statistics as stats
import sys


def audit(root):
    datasets={d:json.loads((root/(d+'.json')).read_text()) for d in ('Edge','X')}
    lines=['# 五种子分组留出评估','',
           '训练、验证、测试的目标比例为 70%／10%／20%。保持分组完整，以下为实际样本数。','',
           '|数据集|种子|训练|验证|测试|测试占比|测试最小类别数|跨集合分组重叠|',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for d,m in datasets.items():
        assert m['kept']+m['duplicates']==m['raw']
        assert set(m['splits'])=={'42','123','2024','3407','7777'}
        for s,r in m['splits'].items():
            a,b,c=r['sizes']
            assert not r['cross_group_overlap'] and a+b+c==m['kept']
            assert list(map(sum,r['counts']))==r['sizes'] and min(map(min,r['counts']))>0
            lines.append(f"|{d}|{s}|{a:,}|{b:,}|{c:,}|{c/m['kept']:.2%}|{min(r['counts'][2])}|0|")
    for d,m in datasets.items():
        lines+=['',f"{d} 原始 {m['raw']:,} 行，去除 {m['duplicates']:,} 行完全重复记录，剩余 {m['kept']:,} 行。保留有效指纹相同但标签冲突的 {m['conflict_rows']:,} 行。"]
    x=datasets['X']
    j=x['labels'].index('Fake_notification')
    support=[s['counts'][2][j] for s in x['splits'].values()]
    lines+=['',f"X 的 Fake_notification 每次测试仅 {min(support)}–{max(support)} 条。各次划分共享源样本，标准差描述划分波动。",'']
    if not (root/'results.csv').exists():
        (root/'splits.md').write_text('\n'.join(lines),encoding='utf8')
        return
    with (root/'results.csv').open(encoding='utf8',newline='') as f:
        raw=list(csv.DictReader(f))
    assert len(raw)==320
    rows={}
    for r in raw:
        d,t,m,k,s=r['dataset'],r['task'],r['method'],int(r['k']),r['seed']
        if m=='All': k=0
        key=(d,t,m,k,s)
        assert key not in rows
        tab=datasets[d]['splits'][s]['counts'][2]
        truth=tab if t=='multiclass' else [tab[0],sum(tab[1:])]
        cm=ast.literal_eval(r['cm'])
        assert list(map(sum,cm))==truth
        f1=stats.mean(2*cm[i][i]/(truth[i]+sum(col)) for i,col in enumerate(zip(*cm)))
        assert abs(f1-float(r['macro_f1']))<1e-10
        vals=ast.literal_eval(r['validation'])
        assert abs(max(vals)-float(r['macro_f1_val']))<1e-10
        assert (r['depth']=='')==(vals[1]>vals[0])
        fields=ast.literal_eval(r['fields'])
        assert len(set(fields))==int(r['k'])
        rows[key]=f1,fields
    lines+=['## 测试 Macro-F1 与选列稳定性','',
        '分数为五种子的均值 ± 样本标准差，单位为百分比。差值为相同种子下 P1-BIC 减 CMIM 的百分点均值。Jaccard 为 P1-BIC 五个特征集合两两比较的均值。全特征为单独参照。','',
        '|数据集|任务|预算|P1-BIC|CMIM|MI|全特征|差值|同选次数|Jaccard|',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for d,meta in datasets.items():
        for t in ('multiclass','binary'):
            for k in (5,2,3,8,12):
                def get(m):
                    return [rows[d,t,m,0 if m=='All' else k,s] for s in meta['splits']]
                def fmt(m):
                    v=[100*a for a,_ in get(m)]
                    return f'{stats.mean(v):.3f} ± {stats.stdev(v):.3f}'
                p,c=get('P1-BIC'),get('CMIM')
                delta=[]; same=0
                for (a,x),(b,y) in zip(p,c):
                    assert x[:-1]==y[:-1]
                    if set(x)==set(y):
                        assert a==b
                        same+=1
                    delta.append(100*(a-b))
                j=stats.mean(len(set(x)&set(y))/len(set(x)|set(y)) for (_,x),(_,y) in combinations(p,2))
                ref=fmt('All') if k==5 else '—'
                lines.append(f"|{d}|{t}|{k}|{fmt('P1-BIC')}|{fmt('CMIM')}|{fmt('MI')}|{ref}|{stats.mean(delta):+.3f}|{same}/5|{j:.3f}|")
    (root/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')


if __name__=='__main__':
    audit(Path(sys.argv[1]))
