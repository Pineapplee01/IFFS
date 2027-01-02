"""Create P2 readable summaries and plots after audit, diagnostics and derived CSVs."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from reports.sample_size_tables import prepare_font
from reports.crossfit_report import KEY, P1

INK='#172f40'
GRAY='#4e6473'
GRID='#d5e0e6'
GB='#00786a'
JOINT='#ac4613'
LABELS={'X':'X-IIoTID','Edge':'Edge-IIoTset'}
ORDER=('joint','GB','KM','Tree')
SCALES=(1,3,100)
STYLES={'GB':(GB,'o'),'joint':(JOINT,'s')}


def read(root,name):
    return pd.read_csv(root/(name+'.csv'))


def additional(root):
    f=read(root,'leaves')
    q=read(root,'choices').query("method=='GB' and k==8").set_index(KEY).sort_index()
    by=f.groupby(KEY)
    assert len(by)==len(q)==180 and by.size().eq(q.fit_groups).all()
    for col,expected in [('fit_mass',1.),('frozen_mass',1.),('frozen_lost',q.frozen_lost),
                         ('fit_gb_gain',q.fit_choice_gain),('frozen_gb_gain',q.frozen_choice_gain),
                         ('frozen_alt_gain',q.frozen_joint_winner_here)]:
        np.testing.assert_allclose(by[col].sum(),expected,rtol=0,atol=1e-8)
    for reason in ['bic','no_split','size','depth']:
        counts=f.reason.eq(reason).groupby([f[k] for k in KEY]).sum()
        np.testing.assert_array_equal(counts,q['stops_'+reason])
    cols=['fit_mass','frozen_mass','fit_lost','frozen_lost','frozen_gb_gain','frozen_alt_gain',
          'frozen_gb_after','frozen_alt_after','frozen_control_gain']
    group=f.groupby(['ds','p','reason'])
    # All 30 directions count, including those without leaves of a particular reason.
    stop=group[cols].sum()/30
    stop['n_leaves']=group.size()
    stop['median_proposed_min']=group.proposed_min.median()
    for v in ['frozen_lost','frozen_gb_gain','frozen_alt_gain']:
        stop[v+'_fraction']=stop[v]/stop.groupby(level=[0,1])[v].transform('sum')
    stop.reset_index().to_csv(root/'stop_summary.csv',index=False)
    red=read(root,'redundancy')
    right=read(root,'winners')
    assert len(right.merge(red,on=KEY+['method','field','control'],validate='one_to_one'))==len(red)==360
    red['subset']=np.where(red.field.eq('Des_port') & red.ds.eq('X'),'Des_port',
                  np.where(red.field.isin(['http.request.method','http.request.version']) & red.ds.eq('Edge'),
                           'HTTP pair','other'))
    tab=red.groupby(['ds','p','method','subset']).agg(n=('side','size'),
           bins=('fit_codes','median'),values=('fit_values','median'),h_given_one=('h_given_one','mean'),
           copy_error=('copy_error','mean'),mode_error=('mode_error','mean'),
           raw_copy_error=('raw_copy_error','mean'),raw_mode_error=('raw_mode_error','mean'),
           missing=('field_missing','mean'),control_missing=('control_missing','mean')).reset_index()
    tab.to_csv(root/'copy_summary.csv',index=False)
    p1=read(P1,'decision').query("branch=='refit' and rf=='scaled' and k==8 and p in [1,3,100]")
    p2=read(root,'rf_summary').query("method=='GB'")
    paired=read(root,'rf_paired').query("baseline=='joint' and mode=='raw'")
    combined=p1[['ds','p','d','gb_leads_seeds']].rename(columns={'d':'p1_delta','gb_leads_seeds':'p1_wins'})
    def link(new):
        return combined.merge(new,on=['ds','p'],validate='one_to_one')
    combined=link(p2.query("mode=='raw'")[['ds','p','d','d_sd','relative_pct','vs_km','vs_tree']])
    combined=link(p2.query("mode=='binned'")[['ds','p','d']].rename(columns={'d':'d_binned'}))
    combined=link(paired[['ds','p','u_higher','u_lower']].rename(columns={'u_higher':'wins','u_lower':'losses'}))
    assert len(combined)==6
    combined.to_csv(root/'p1_p2.csv',index=False)


def clean(axis):
    axis.spines[:].set_visible(False)
    axis.tick_params(axis='both',length=0,pad=6,labelsize=10)
    axis.set_axisbelow(True)
    axis.grid(axis='x',color=GRID,linewidth=.8)


def evidence(root):
    prepare_font()
    stats=read(root,'stability').query("comparison=='fixed' and k==8")
    rf=read(root,'rf_summary').query("mode=='raw'")
    fig,axes=plt.subplots(2,2,figsize=(13.5,7.8))
    fig.subplots_adjust(left=.129,right=.956,bottom=.154,top=.758,wspace=.25,hspace=.53)
    fig.text(.043,.927,'第八列的首选越稳定，预测收益就越高吗？',size=20,weight='bold',color=INK)
    fig.text(.043,.863,'同一拟合前缀，左图比较核验半区重计的首选，右图比较第八列相对前七列的分类收益。',size=11.5,color=GRAY)
    fig.text(.766,.933,'●  GB 粒球',size=12,color=GB,weight='bold')
    fig.text(.864,.933,'■  joint 联合条件',size=12,color=JOINT,weight='bold')
    for i,(ds,label) in enumerate(LABELS.items()):
        for j in (0,1):
            a=axes[i,j]
            clean(a)
            a.set_title(label+('   /   首选一致方向数（共 30）' if not j else '   /   内部 RF 的 Macro-F1 增量（百分点）'),
                        loc='left',pad=10,color=INK,size=12,weight='bold')
            a.set_ylim(-.45,2.45)
            a.set_yticks([2,1,0],labels=['1%','3%','100%'])
            if j==0:
                a.set_xlim(-1,34)
                a.set_xticks([0,5,10,15,20,25,30])
            elif i==0:
                a.set_xlim(-.15,2.2)
                a.set_xticks([0,.5,1,1.5,2])
            else:
                a.set_xlim(-1.75,10.3)
                a.set_xticks([0,2,4,6,8,10])
            a.axvline(0,color=GRAY,lw=1)
            for idx,p in enumerate(SCALES):
                y=2-idx
                for m,off in [('GB',.142),('joint',-.142)]:
                    color,marker=STYLES[m]
                    df=rf if j else stats
                    row=df[(df.ds==ds)&(df.p==p)&(df.method==m)].iloc[0]
                    value=row.u if j else row.first_n
                    a.plot([0,value],[y+off]*2,lw=2,color=color,alpha=.55)
                    a.plot(value,y+off,marker=marker,color=color,ms=7)
                    fmt=f'{value:+.2f}' if j else f'{int(value)}'
                    a.annotate(fmt,(value,y+off),xytext=(8 if value>=0 else -8,0),
                        textcoords='offset points',color=color,ha='right' if value<0 else 'left',
                        va='center',fontsize=10.2,weight='bold')
    fig.text(.043,.067,'比例指拆半前的开发样本规模，每方向只用其中约一半训练。左右指标含义不同。右侧两图横轴范围不同。',fontsize=10.2,color=GRAY)
    fig.savefig(root/'evidence.png',dpi=155)
    plt.close(fig)


def conditioning(root):
    prepare_font()
    a=read(root,'control_summary')
    b=read(root,'choice_summary')
    fig,axes=plt.subplots(1,2,figsize=(13.4,6.4))
    fig.subplots_adjust(left=.064,right=.977,bottom=.237,top=.742,wspace=.21)
    fig.text(.043,.906,'把一个已选字段放回条件后，候选还剩多少增益？',size=19.5,weight='bold',color=INK)
    fig.text(.043,.836,'1% 开发样本，八字段。固定拟合侧选中的两列，在同一核验半区用三种条件重算经验增益（bit）。',size=11.2,color=GRAY)
    for i,(ds,label) in enumerate(LABELS.items()):
        ax=axes[i]
        ax.spines[:].set_visible(False)
        ax.grid(axis='y',color=GRID,lw=.8)
        ax.set_axisbelow(True)
        ax.set_title(label,loc='left',pad=10,weight='bold',fontsize=13.5,color=INK)
        ax.tick_params(length=0,pad=7,labelsize=10.5)
        ax.set_ylim(0,.715)
        ax.set_yticks(np.arange(0,.71,.2))
        ax.set_xticks(range(3),labels=['球号 G','球号 G + 单列 s','完整前缀 S'])
        for m,off in [('GB',-.184),('joint',.184)]:
            row=a[(a.ds==ds)&(a.p==1)&(a.method==m)].iloc[0]
            raw=b[(b.ds==ds)&(b.k==8)&(b.p==1)&(b.method==m)].iloc[0]
            vals=[row.frozen_gb,row.frozen_with,raw.frozen_choice_joint]
            ax.bar(np.arange(3)+off,vals,width=.345,color=STYLES[m][0])
            for j,v in enumerate(vals):
                ax.text(j+off,v+.016,f'{v:.4f}' if v<.01 else f'{v:.3f}',
                        ha='center',fontsize=10.2,color=STYLES[m][0],weight='bold')
    fig.text(.054,.119,'■  GB 选出的字段',color=GB,fontsize=11.1,weight='bold')
    fig.text(.215,.119,'■  joint 选出的字段',color=JOINT,fontsize=11.1,weight='bold')
    fig.text(.054,.051,'单列 s 在拟合半区选定，取使 GB 入选列球内增益最低的前缀字段。两列使用同一个 s。柱高为核验侧的平均得分。',size=10.1,color=GRAY)
    fig.savefig(root/'conditioning.png',dpi=155)
    plt.close(fig)


def tables(root):
    st=read(root,'stability')
    rf=read(root,'rf_summary')
    parts=read(root,'choice_summary')
    comp=read(root,'p1_p2')
    labels={'fixed':'拟合与核验，分区冻结','independent':'拟合与核验，核验侧重建分区','partition':'核验样本相同，冻结分区与重建分区'}
    lines=['# P2 完整结果表','','[研究解读](README.md) · [交互浏览](explore.html) · [复算说明](../../docs/p2_crossfit.md)','',
      '每个比例指拆半前的开发样本。每个条件有 5 个种子、3 个外层折、2 个方向。先平均同一折的方向，再平均各折，最后对种子均值计算平均值和样本标准差。计数按 30 个方向给出。','',
      '## 八字段的内部 RF 结果','',
      '前缀列为七字段 Macro-F1。各方法列均为八字段 Macro-F1。U 为 GB 相对七字段的增量，D 为 GB 减 joint，均用百分点。胜/平/负按五个种子的 D 计数。P1 为独立外层比较，P2 的 A/B 是原开发区内部的核验。']
    for mode,desc in [('raw','前七列和新增列使用 RF 的常规输入'),('binned','只将第八列替换成评分所见分箱')]:
        lines+=['','### '+desc,'','|数据|比例|前缀|joint|GB|KM|Tree|U|D ± SD|胜/平/负|GB − KM|GB − Tree|',
                '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        win=read(root,'rf_paired')
        for ds in LABELS:
            for p in SCALES:
                a=rf[(rf.ds==ds)&(rf.p==p)&(rf['mode']==mode)].set_index('method')
                b=a.loc['GB']
                v=win[(win.ds==ds)&(win.p==p)&(win['mode']==mode)&(win.baseline=='joint')].iloc[0]
                x,y=int(v.u_higher),int(v.u_lower)
                scores='|'.join(f'{a.loc[name].macro_f1:.4f}' for name in ['prefix',*ORDER])
                lines.append(f'|{ds}|{p}%|{scores}|{b.u:+.2f}|{b.d:+.2f} ± {b.d_sd:.2f}|{x}/{5-x-y}/{y}|{b.vs_km:+.2f}|{b.vs_tree:+.2f}|')
    lines+=['','## 八字段两个阶段的配对差值','','同一比例下，P1 与 P2 的实际拟合量和评价集不同。相对变化是逐种子 GB 相对 joint 的 Macro-F1 百分比变化再平均。','',
            '|数据|比例|P1 的 D|P2 的 D|P2 相对变化|只分箱第八列的 D|','|---|---:|---:|---:|---:|---:|']
    for z in comp.itertuples():
        lines.append(f'|{z.ds}|{z.p}%|{z.p1_delta:+.3f}|{z.d:+.3f}|{z.relative_pct:+.2f}%|{z.d_binned:+.3f}|')
    lines+=['','## 候选得分差与排名复现','','MAE 是候选增益的平均绝对差（bit）。ρ 是 Spearman 相关。常量向量使相关不可定义，单列有效数。首选为按原列序破并列后相同的方向数，唯一一致率分母仅含双方均有唯一第一名的方向。左/右按每张表标题的顺序。','',
            '重建时保留拟合侧的编码、前缀和候选。第三张表只比较同一批核验样本上的划分变化。joint 的分区规则按前缀取值完全相等，因而第三张表中两列向量相同。']
    for cmp,title in labels.items():
        for ds in LABELS:
            lines+=['',f'### {LABELS[ds]} · {title}','','|预算|比例|方法|MAE ± SD|ρ ± SD|ρ 有效|首选相同|唯一一致|最高分并列 左/右|全零 左/右|',
                    '|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|']
            t=st[(st.ds==ds)&(st.comparison==cmp)].set_index(['k','p','method'])
            for k in sorted(t.index.unique(0)):
                for p in SCALES:
                    for m in ORDER:
                        q=t.loc[k,p,m]
                        lines.append(f'|{k}|{p}%|{m}|{q.mae:.5f} ± {q.mae_sd:.5f}|{q.rho:.3f} ± {q.rho_sd:.3f}|'
                                     f'{int(q.rho_valid)}|{int(q.first_n)}|{int(q.unique_correct)}/{int(q["unique"])}|'
                                     f'{int(q.left_tied)}/{int(q.right_tied)}|{int(q.left_zero)}/{int(q.right_zero)}|')
    lines+=['','## 分区与同列核对','','M 为拟合组数中位数。ARI 比较核验侧冻结与重建的分区。ΔH 为核验侧分区相对 joint 增加的标签条件熵。后面两列对同一个拟合侧获选字段比较本方法与完整联合条件的核验增益。收益和熵以 bit 表示。','',
            '|数据|预算|比例|方法|M|ARI|ΔH|本分区得分|联合得分|联合零分方向|由前缀决定的方向|','|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    for v in parts.itertuples():
        lines.append(f'|{v.ds}|{v.k}|{v.p}%|{v.method}|{v.groups:g}|{v.ari:.3f}|{v.frozen_lost:.4f}|'
                     f'{v.frozen_choice_gain:.5f}|{v.frozen_choice_joint:.5f}|{v.frozen_joint_zero_n}|{v.frozen_determined_n}|')
    (root/'tables.md').write_text('\n'.join(lines)+'\n',encoding='utf8')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('out',type=Path)
    dest=ap.parse_args().out
    additional(dest)
    tables(dest)
    evidence(dest)
    conditioning(dest)

