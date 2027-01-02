"""Render C1 full comparison tables and paired mechanism diagnostics."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ORDER=['prefix','CMIM','joint','GB','GB_min','GB_copy','GB_res','GB_guard','GB_in','GB_review',
       'GB_strict','GB_loose','GB_zero','GB_weak','KM','KM_guard','KM_review','Tree','Tree_guard','Tree_review']
MAIN=['GB','GB_copy','GB_res','GB_guard','GB_min','GB_review','joint']
LABEL={'prefix':'原前缀','joint':'完整联合条件','GB':'原粒球','GB_guard':'联合降权','GB_copy':'仅可预测性',
       'GB_res':'仅剩余增益','GB_min':'逐列最小值','GB_review':'触发后 joint 复核',
       'GB_strict':'严格阈值','GB_loose':'宽松阈值','GB_in':'原位估计','GB_zero':'置零','GB_weak':'轻度降权',
       'CMIM':'CMIM','KM':'K-means','Tree':'熵树','KM_guard':'K-means 降权','KM_review':'K-means 复核',
       'Tree_guard':'熵树降权','Tree_review':'熵树复核'}


def fmt(x,n=2,sign=False):
    if pd.isna(x):
        return '—'
    if abs(x)<.5*10**-n:
        x=0.
    return format(x,('+' if sign and x!=0 else '')+'.'+str(n)+'f')


def save_tables(out):
    s=pd.read_csv(out/'summary.csv')
    assert set(s.method)==set(ORDER)
    lines=['# C1 全部候选评价消融结果','',
        '[研究解读](README.md) · [交互核验](explore.html) · [事前方案](../../docs/c1_candidate_ablation.md) · [汇总 CSV](summary.csv) · [逐折 CSV](folds.csv)','',
        '每行使用同一规模的 CMIM 前缀，只改变下一列。在固定的外层测试折评估。1%、3%、100% 为主要观察档，10%、30% 为中间规模。5 个种子各 3 折。各折等权，± 为五个种子均值的样本标准差。','',
        'U 是相对原前缀的 Macro-F1 增量。ΔGB 和 Δjoint 分别为相对原 GB 与完整联合条件的百分点差。胜/平/负按五个种子的 ΔGB 统计。正负均用未舍入值判定。少数类为全开发区样本最少的三种攻击。误报率分母为真实正常流量。','',
        'HTTP 计数只标记加列时补齐请求方法与版本的折。ICMP/UDP 列计入选中 icmp.checksum 或 udp.stream 的折。互误率为两种 DDoS 相互误判的样本占两类真实样本的比例。外层近复制依据独立于评分的单列众数预测探针，统计单位为折，不能与 HTTP 次数相加。前缀没有新增列，相关项记为横线。','',
        '## 方法索引','', '　·　'.join('`'+m+'` '+LABEL[m] for m in ORDER),'']
    for k in (8,5):
        for ds in ('Edge','X'):
            for p in sorted(s.p.unique()):
                group=s[(s.k==k)&(s.ds==ds)&(s.p==p)].set_index('method')
                lines+=['## '+ds+'　'+str(k)+' 字段　'+str(p)+'%','']
                extra=['HTTP','ICMP/UDP','互误 %'] if ds=='Edge' else ['目的端口','进程统计']
                headings=['方法','Macro-F1 ± SD','U','ΔGB','Δjoint','胜/平/负','少数召回 %','正常误报 %',*extra,'外层近复制','与原 GB 同列']
                lines+=['|'+'|'.join(headings)+'|','|---|'+'---:|'*(len(headings)-1)]
                for m in ORDER:
                    t=group.loc[m]
                    def count(name):
                        return str(int(t[name])) if m!='prefix' else '—'
                    wins=f'{int(t.vs_gb_wins)}/{int(t.seeds-t.vs_gb_wins-t.vs_gb_losses)}/{int(t.vs_gb_losses)}'
                    method='**'+m+'**' if m in ['GB_guard','GB_review'] else m
                    row=[method,fmt(t.f1,4)+' ± '+fmt(t.f1_sd,4),fmt(t.u,sign=True),fmt(t.vs_gb,sign=True),
                         fmt(t.d,sign=True),wins,fmt(t.rare),fmt(t.far)]
                    row+=([count('http_n'),count('icmp_udp_n'),fmt(t.pair)] if ds=='Edge'
                          else [count('port_n'),count('process_n')])
                    row+=[count('near_n'),count('match_gb_n')]
                    lines.append('|'+'|'.join(row)+'|')
                lines.append('')
    (out/'tables.md').write_text('\n'.join(lines)+'\n',encoding='utf8')


def compare_ranks(out):
    r=pd.read_csv(out/'ranking.csv')
    g=pd.read_csv(out/'leaf_groups.csv')
    key=['ds','seed','fold','p','k']
    cols=['gb_B','gb_J','guard_B','guard_J','j_B','j_J','h','exact_h','loss']
    t=g.groupby(key+['stage'])[cols].sum().unstack()
    t.columns=[b+'_'+a for a,b in t.columns]
    a=r.query('k==8').merge(t.reset_index(),on=key,validate='one_to_one')
    for stage in ('fit','test'):
        a[stage+'_gb_gap']=a[stage+'_guard_B']-a[stage+'_j_B']
        a[stage+'_joint_gap']=a[stage+'_guard_J']-a[stage+'_j_J']
        a[stage+'_gap_change']=a[stage+'_gb_gap']-a[stage+'_joint_gap']
    a['same']=a.guard==a.joint
    a['switch']=a.guard!=a.orig
    a['ahead_B']=a.test_gb_gap>1e-10
    a['ahead_J']=a.test_joint_gap>1e-10
    a['behind_J']=a.test_joint_gap < -1e-10
    a['reversal']=(a.ahead_B & a.behind_J)
    a['fit_reversal']=(a.fit_gb_gap>1e-10)&(a.fit_joint_gap < -1e-10)
    all_rows=[]
    for name,sub in [('all',a),('changed',a[a.switch]),('guard_tcp',a[a.guard=='tcp.checksum']),
                     ('different',a[~a.same]),('http_orig',a[a.orig_http==1])]:
        for (ds,p),v in sub.groupby(['ds','p']):
            keys=['orig_u','guard_u','review_u','joint_u','guard_vs_gb','guard_d','review_d','orig_pair',
                 'guard_pair','joint_pair','guard_e','guard_e0','guard_r','near_error','near_base',
                 'fit_gb_gap','fit_joint_gap','test_gb_gap','test_joint_gap','test_gap_change',
                 'fit_loss','test_loss','test_guard_B','test_j_B','test_guard_J','test_j_J']
            row={k:v[k].mean() for k in keys}
            row.update({k+'_n':int(v[k].sum()) for k in ['switch','same','reversal','fit_reversal','ahead_B','behind_J','guard_near','guard_joint_zero']})
            all_rows.append(dict(ds=ds,p=p,subset=name,n=len(v),rank_before=v.joint_rank_B.median(),
                                 rank_after=v.joint_rank_guard.median(),**row))
    a.to_csv(out/'gap_directions.csv',index=False)
    pd.DataFrame(all_rows).to_csv(out/'gap_summary.csv',index=False)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('folder',type=Path)
    folder=ap.parse_args().folder
    save_tables(folder)
    compare_ranks(folder)

