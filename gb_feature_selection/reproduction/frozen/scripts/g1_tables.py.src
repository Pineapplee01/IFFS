"""All G1 aggregate comparisons, preserving the prespecified method order."""
import argparse
from pathlib import Path
import json
import pandas as pd

ORDER=['prefix','CMIM','joint','GB','G1','GB_guard','G1_guard','GB_review','G1_review',
       'KM','KM1','Tree','Tree1','KM_guard','KM1_guard','Tree_guard','Tree1_guard',
       'KM_review','KM1_review','Tree_review','Tree1_review']


def fmt(x,n=2,signed=False):
    if pd.isna(x):
        return '—'
    if abs(x)<.5*10**(-n):
        x=0.
    return format(x,('+' if signed and x else '')+'.'+str(n)+'f').replace('-','−')


def wins(t,measure='vs_gb'):
    a,b=int(t[measure+'_wins']),int(t[measure+'_losses'])
    return f'{a}/{int(t.seeds)-a-b}/{b}'


def build(out):
    frame=pd.read_csv(out/'summary.csv')
    cfg=json.loads((out/'checks.json').read_text(encoding='utf8'))['config']
    assert set(ORDER)==set(cfg['methods'])
    lines=['# G1　固定前缀的 21 种设置',
           '[研究解读](README.md) · [交互核验](explore.html) · [预定判据](../../docs/g1_generation.md) · [汇总](summary.csv) · [逐种子](seeds.csv) · [逐折](folds.csv)',
           '每个规模在同一外层折内固定 CMIM 的前 4 或 7 列。U 表示相对原前缀的 Macro-F1 加列收益。ΔGB、Δjoint 分别相对原球内评分、完整联合条件。差值单位均为百分点。± 为三折先平均后五个种子之间的样本标准差。胜/平/负根据未舍入的 ΔGB 判定。少数攻击召回和正常误报为百分数。',
           'GB 为原分区，G1 仅在首次几何提案不合法时提供备用起点。KM、Tree 以原球数为目标，KM1、Tree1 匹配新球数。guard 为双条件降权，review 为触发后 joint 复核。GB 与 G1 为主对比。prefix 表示不加列。',
           'Edge 的 HTTP 是补齐请求方法与版本的次数，TCP 统计校验和，ICMP/UDP 统计 ICMP 校验和或 UDP 流编号。互误率以两类 DDoS 真实样本数之和为分母。X 中分别统计目的端口与进程字段。近复制使用外层单列众数预测探针。各字段次数按折计。',
           '[候选与名次](candidates.csv) · [原叶归属](region_summary.csv) · [新旧分区](partitions.csv) · [交叉核验](cross_summary.csv) · [类级贡献](class_summary.csv) · [替换流向](transitions.csv)']
    sections=[]
    for ds in ('Edge','X'):
        for k in (8,5):
            for p in cfg['scales']:
                rows=frame[(frame.ds==ds)&(frame.p==p)&(frame.k==k)].set_index('method')
                assert len(rows)==len(ORDER)
                cols=['方法','Macro-F1 ± SD','U','ΔGB ± SD','胜/平/负','Δjoint','少数召回 %','误报 %']
                cols+=['HTTP','TCP','ICMP/UDP','互误 %'] if ds=='Edge' else ['目的端口','进程字段']
                cols+=['近复制','同选 GB']
                block=[f'## {ds}　{k} 字段　开发样本 {p}%', '',
                       '|'+'|'.join(cols)+'|','|---|'+'---:|'*(len(cols)-1)]
                for method in ORDER:
                    t=rows.loc[method]
                    field=method!='prefix'
                    def count(n):
                        return str(int(t[n+'_n'])) if field else '—'
                    row=[('**'+method+'**' if method in ('GB','G1') else method),
                         fmt(t.f1,4)+' ± '+fmt(t.f1_sd,4),fmt(t.u,signed=True),
                         fmt(t.vs_gb,signed=True)+' ± '+fmt(t.vs_gb_sd),wins(t),fmt(t.d,signed=True),
                         fmt(t.rare),fmt(t.far)]
                    row+=([count('http'),count('tcp'),count('icmp_udp'),fmt(t.pair)]
                          if ds=='Edge' else [count('port'),count('process')])
                    row+=[count('near'),count('match_gb')]
                    block.append('|'+'|'.join(row)+'|')
                sections.append('\n'.join(block))
    (out/'tables.md').write_text('\n\n'.join(lines+sections)+'\n',encoding='utf8')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    build(parser.parse_args().folder)

