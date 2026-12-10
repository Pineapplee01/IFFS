"""Render local experiment metrics to a self-contained HTML report (no JS/CDN)."""
from __future__ import annotations

import argparse
import csv
import html
import math
import statistics
from collections import defaultdict
from pathlib import Path

FS=(Path(__file__).resolve().parents[1]/"gbfs").is_dir()
def esc(value):return html.escape(str(value),quote=True)
def read(path):
    if not path.is_file(): return []
    with path.open(encoding="utf-8-sig",newline="") as f: return list(csv.DictReader(f))
def table(rows,cols=None,limit=24):
    if not rows: return '<p>本次配置没有这一项记录。</p>'
    keys=list(rows[0]) if cols is None else [k for k in cols if k in rows[0]]
    def fmt(v):
        try:
            return f"{float(v):.4f}" if len(str(v))>7 and str(v).replace(".","",1).isdigit() else esc(v)
        except ValueError:return esc(v)
    return '<div class="scroll"><table><thead><tr>'+''.join(f'<th>{esc(k)}</th>' for k in keys)+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{fmt(r.get(k,""))}</td>' for k in keys)+'</tr>' for r in rows[:limit])+'</tbody></table></div>'
def bar_chart(means):
    if not means: return ""
    height=60+len(means)*32
    items=[f'<svg viewBox="0 0 800 {height}" role="img" aria-label="不同方法的 Macro F1，刻度从零到一" xmlns="http://www.w3.org/2000/svg">']
    for n in range(5):
        x=265+100*n;items.append(f'<path d="M{x} 22 V{height-20}" stroke="#dde6eb"/><text x="{x}" y="15" text-anchor="middle">{n/4:g}</text>')
    for i,(tag,value) in enumerate(sorted(means.items())):
        y=31+i*32; w=max(0,min(1,value))*400
        items.append(f'<text x="252" y="{y+14}" text-anchor="end">{esc(tag)}</text><rect x="265" y="{y}" width="{w:.2f}" height="18" rx="2" fill="#28788b"/><text x="{273+w:.2f}" y="{y+14}">{value:.3f}</text>')
    return ''.join(items)+'</svg>'
def main():
    p=argparse.ArgumentParser();p.add_argument('--results',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--demo',action='store_true');a=p.parse_args()
    base=a.results
    if FS:
        rows=read(base/'result.csv')
    else:
        rows=read(base/'summary.csv')  # this unified table is created only by frozen evaluation
    if not rows:raise SystemExit('Cannot find finished result.csv / summary.csv. Run evaluation first.')
    all_test=[r for r in rows if str(r.get('split',r.get('phase','test'))).lower() in ('test','testing')]
    view=all_test or rows
    def get(r,keys,default=''):
        for k in keys:
            if r.get(k) not in ('',None):return r[k]
        return default
    groups=defaultdict(list)
    for r in view:
        key=get(r,['method','model','variant','algorithm'],'model')
        cond=get(r,['k','k_actual','budget','label_fraction','fraction','label_ratio','ratio','rate'])
        try: val=float(get(r,['macro_f1','test_macro_f1','macro_f1_mean','mean_macro_f1']))
        except (ValueError,TypeError):continue
        if not math.isfinite(val):continue
        mode=get(r,['mode'])
        tag=f'{key}  [{cond}]' if cond!='' else key
        if mode and len({v.get('mode') for v in view})>1:tag=f'{mode}: {tag}'
        groups[tag].append(val)
    if not groups:raise SystemExit(f"Macro-F1 column not recognized: {list(rows[0])}")
    head='粒球局部条件增益特征选择' if FS else '粒球原型半监督多分类入侵检测'
    figure=bar_chart({k:statistics.mean(v) for k,v in groups.items()})
    columns=['method','model','seed','split','k','budget','fraction','label_fraction','label_ratio','macro_f1','test_macro_f1','attack_recall','normal_far','rare_attack_macro_recall','n_train_labels']
    usecols=columns if len(set(columns)&set(view[0]))>=3 else None
    table_data=table(view,usecols)
    if FS:
        selected=[r for r in read(base/'fields.csv') if r.get('method')=='gb_purity']
        diag='<h2>纯度引导方法实际选中的字段</h2>'+table(selected,['seed','rank','field'],30)
    else:
        ar=[r for r in read(base/'audit.csv') if r.get('method')=='gb_proto' and r.get('mode')=='stratified' and abs(float(r['budget'])-.10)<1e-8]
        diag='<h2>10% 预算：原型方法的逐轮补标审计</h2>'+table(ar,['seed','round','true_class','accepted','correct','coverage','correct_new','wrong_withdrawn','attack_as_normal','wrong_attack_type'],36)
        pts=defaultdict(lambda:defaultdict(list))
        for r in view:
            if r.get('mode')=='stratified':
                pts[r['method']][float(r['budget'])].append(float(r['macro_f1']))
        levels=sorted({b for d in pts.values() for b in d},reverse=True)
        if len(levels)>1:
            color=['#14677e','#b85e1a','#835ca5','#26733e','#a63b57','#52626a']
            def cx(v):return 86+levels.index(v)*500/(len(levels)-1)
            def cy(v):return 207-170*v
            ss=['<svg viewBox="0 0 800 255" role="img" aria-label="标注预算与测试 Macro-F1">']
            for y in (0,.25,.5,.75,1):
                ss.append(f'<path d="M80 {cy(y)} H590" stroke="#dce6ea"/><text x="69" y="{cy(y)+3}" text-anchor="end">{y:g}</text>')
            for b in levels:ss.append(f'<text x="{cx(b)}" y="232" text-anchor="middle">{b*100:g}%</text>')
            for j,(m,vals) in enumerate(sorted(pts.items())):
                cc=color[j%len(color)]; points=' '.join(f'{cx(b):.1f},{cy(statistics.mean(vals[b])):.1f}' for b in levels if b in vals)
                ss.append(f'<polyline points="{points}" fill="none" stroke="{cc}" stroke-width="2"/>')
                for b,v in vals.items():ss.append(f'<circle cx="{cx(b)}" cy="{cy(statistics.mean(v))}" r="3.2" fill="{cc}"/>')
                ss.append(f'<text x="614" y="{52+j*24}" style="fill:{cc}">{esc(m)}</text>')
            ss.append('</svg>');diag='<h2>标注预算递减曲线</h2><p>横轴为开发集可见标签比例（含验证标签），纵轴为测试 Macro-F1。</p>'+''.join(ss)+diag

    links=[]
    for f in sorted([*base.glob('*.csv'),*base.glob('*.json')]):
        import os
        rel=os.path.relpath(f,a.out.parent).replace(os.sep,'/')
        links.append(f'<li><a href="{esc(rel)}">{esc(f.name)}</a></li>')
    detail='<p>分别比较相同字段预算下的检测表现，另查看字段选择轨迹、局部计数和筛选耗时。</p>' if FS else '<p>完整方法和不使用原型损失的方法共享可见标签。测试标签与隐藏训练标签只在最终评估阶段用于统计。</p>'
    source_note='本次为合成流量演示。图表来自本次运行，不是公开工业数据集实验结论。' if a.demo else '本报告汇总指定输出目录中的结果；数据集、角色划分和种子见相应实验元数据。'
    text=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{head} · 实验报告</title><style>
body{{max-width:980px;margin:44px auto;padding:0 24px;color:#1c313c;font:16px/1.6 system-ui,sans-serif}} header{{border-bottom:2px solid #237184}}h1{{font-size:28px}}h2{{font-size:20px;margin-top:32px}}small{{color:#4c6170}}svg{{width:100%;max-height:680px;background:#f6f9fa}}svg text{{font:13px sans-serif;fill:#29434d}}.scroll{{overflow:auto}}table{{border-collapse:collapse;font-variant-numeric:tabular-nums}}th,td{{padding:.42em .65em;border-bottom:1px solid #d6e2e6;text-align:left;font-size:13px;white-space:nowrap}}th{{background:#ecf3f4}}a{{color:#006a83}}
</style><header><small>TrustLab · 实验记录</small><h1>{head}</h1><p>{source_note}</p></header><h2>Macro-F1 对照（0–1）</h2>{detail}<p>同一方法和预算有多次结果时，条形图显示算术平均值。精确数值与每个种子的结果见下表及 CSV。</p>{figure}<h2>运行结果（前 24 条）</h2>{table_data}{diag}<h2>实验文件</h2><ul>{''.join(links)}</ul></html>'''
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(text,encoding='utf-8');print(a.out)
if __name__=='__main__':main()
