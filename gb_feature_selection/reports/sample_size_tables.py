"""Readable P1 tables and paired visualizations. Inputs are the audited CSVs."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FuncFormatter

BUDGETS=(5,8,12)
SIZES=(1,3,10,30,100)
DATASETS={'X':'X-IIoTID','Edge':'Edge-IIoTset'}
PANELS={('refit','scaled'):'逐规模前缀 · 同规模 RF',('refit','full'):'逐规模前缀 · 全量 RF',
        ('locked','scaled'):'锁定前缀 · 同规模 RF',('locked','full'):'锁定前缀 · 全量 RF'}
INK='#152d3d'
SUB='#486176'
TEAL='#00766b'
ORANGE='#b14c15'
LINE='#d3dfe6'


def prepare_font():
    fonts={f.name for f in font_manager.fontManager.ttflist}
    for choice in ('Microsoft YaHei','Source Han Sans SC','Noto Sans CJK SC','SimHei'):
        if choice in fonts:
            plt.rcParams['font.family']=choice
            break
    else:
        raise RuntimeError('A Chinese font is required to render the charts')
    plt.rcParams.update({'axes.unicode_minus':False,'text.color':INK,'xtick.color':SUB,
                         'ytick.color':SUB,'axes.labelcolor':SUB,'figure.facecolor':'white'})


def curves(contrast,out):
    prepare_font()
    d=contrast.query("branch=='refit' and rf=='scaled'")
    fig,ax=plt.subplots(2,3,figsize=(14,7.9))
    fig.subplots_adjust(left=.069,right=.975,bottom=.148,top=.796,wspace=.24,hspace=.42)
    fig.text(.052,.928,'新增一个字段，测试 Macro-F1 改变多少？',size=21,weight='bold')
    fig.text(.052,.866,'逐规模重新选择 CMIM 前缀，随机森林使用相同规模训练。每个点与同折、同一前缀比较。',size=11.5,color=SUB)
    fig.text(.745,.93,'●  GB 粒球',color=TEAL,weight='bold',size=12)
    fig.text(.849,.93,'■  joint 联合条件',color=ORANGE,weight='bold',size=12)
    x=np.arange(len(SIZES))
    for i,(ds,title) in enumerate(DATASETS.items()):
        for j,k in enumerate(BUDGETS):
            a=ax[i,j]
            t=d[(d.ds==ds)&(d.k==k)].sort_values('p')
            assert list(t.p)==list(SIZES)
            a.set_title(f'{title}   /   {k} 字段',loc='left',fontsize=12.5,weight='bold',pad=9)
            for col,color,m,ls in [('u_gb',TEAL,'o','-'),('u_joint',ORANGE,'s','--')]:
                a.plot(x,t[col],color=color,marker=m,lw=2,ms=6.5 if m=='o' else 5,
                       linestyle=ls,markerfacecolor=color if m=='o' else 'white',
                       markeredgewidth=1.6,zorder=4)
            a.spines[:].set_visible(False)
            a.grid(axis='y',color=LINE,linewidth=.65)
            a.axhline(0,color=SUB,linewidth=1)
            a.set_xlim(-.25,4.25)
            a.set_xticks(x,labels=[f'{z}%' for z in SIZES])
            a.tick_params(axis='both',length=0,pad=6)
            a.yaxis.set_major_locator(MaxNLocator(nbins=5))
            a.yaxis.set_major_formatter(FuncFormatter(lambda y,pos: f'{y:g}'))
            a.margins(y=.14)
            if j==0:
                a.set_ylabel('增量（百分点）',labelpad=8)
    fig.text(.052,.06,'横轴为开发区训练记录比例（等距展示）。五个种子分别取三折均值后等权平均。各图纵轴独立，零线以下表示加列后平均成绩下降。',size=10.5,color=SUB)
    fig.savefig(out/'increment.png',dpi=165)
    plt.close(fig)


def heat(contrast,out):
    prepare_font()
    fig=plt.figure(figsize=(14,8.4))
    fig.text(.05,.926,'粒球相对联合条件的优势，是否随训练量减少而扩大？',size=20.3,weight='bold')
    fig.text(.05,.869,'每格为同折 GB 减 joint 的 Macro-F1 差（百分点）。正值表示 GB 更高，100% 列是各自的全量基准。',size=11.5,color=SUB)
    fig.text(.773,.82,'较低',color=ORANGE,size=10)
    fig.text(.922,.82,'较高',color=TEAL,size=10)
    from matplotlib.colors import LinearSegmentedColormap
    cmap=LinearSegmentedColormap.from_list('paired',['#9c4015','#ffe4d2','#f4f6f8','#b1e6db','#00685c'])
    lim=max(1.,float(contrast.d.abs().max()))
    legend=fig.add_axes([.815,.826,.1,.015])
    legend.imshow(np.linspace(0,1,101)[None,:],cmap=cmap,aspect='auto')
    legend.set_axis_off()
    for j,(ds,title) in enumerate(DATASETS.items()):
        left=.26+j*.365
        fig.text(left+.16,.792,title,size=13.5,weight='bold',ha='center')
        for i,((branch,rf),name) in enumerate(PANELS.items()):
            top=.738-.165*i
            a=fig.add_axes([left,top-.14,.324,.14])
            if j==0:
                fig.text(.05,top-.060,name,size=11.3,weight='bold',va='center')
            t=contrast.query("ds==@ds and branch==@branch and rf==@rf").pivot(index='k',columns='p',values='d')
            vals=t.loc[list(BUDGETS),list(SIZES)].to_numpy()
            a.imshow(vals,cmap=cmap,vmin=-lim,vmax=lim,aspect='auto')
            for u in range(3):
                for v in range(5):
                    z=vals[u,v]
                    a.text(v,u,f'{z:+.2f}' if abs(z)>=.005 else '0.00',ha='center',va='center',
                           fontsize=10.5,color='white' if abs(z)>.78*lim else INK)
            a.set_yticks(range(3),labels=[f'k={k}' for k in BUDGETS])
            a.set_xticks(range(5),labels=[f'{z}%' for z in SIZES])
            a.tick_params(axis='both',length=0,labeltop=i==0,labelbottom=False,top=False,pad=5)
            a.set_xticks(np.arange(-.5,5,1),minor=True)
            a.set_yticks(np.arange(-.5,3,1),minor=True)
            a.grid(which='minor',color='white',linewidth=1.5)
            a.tick_params(which='minor',length=0)
            a.spines[:].set_visible(False)
    fig.text(.05,.048,'锁定前缀取自 1% 训练集。全量 RF 只扩大分类器的训练数据，候选评分仍按各列所示比例拟合。深浅按全图最大绝对值统一映射。',color=SUB,fontsize=10)
    fig.savefig(out/'controls.png',dpi=165)
    plt.close(fig)


def tables(summary,decision,support,out):
    lines=['# P1 训练规模曲线全表','',
           '同一折内，所有方法共用相同的已选字段。下表先对三折等权平均，再对五个种子等权平均。前缀列为少一列的 RF Macro-F1，后续六列为补到预算后的成绩。',
           '','U 为加一列相对前缀的增量，D 为 GB 减 joint，ΔD 为当前 D 减同路径的全量 D，单位均为百分点。胜/平/负比较 GB 与 joint。三项同向指该种子同时满足 joint 的 U 低于全量、D 为正且 ΔD 为正。100% 仅作比较基准。','',
           '低频召回、误报、交叉熵、种子标准差及其他基线的配对差值见 [summary.csv](summary.csv)。每个测试折保留全部类别。']
    for (branch,rf),desc in PANELS.items():
        lines += ['',f'## {desc}']
        for ds,label in DATASETS.items():
            m=summary.query('ds==@ds and branch==@branch and rf==@rf')
            metric=m.pivot(index=['k','p'],columns='method',values='macro_f1')
            gb=m.query("method=='GB'").set_index(['k','p'])
            d=decision.query('ds==@ds and branch==@branch and rf==@rf').set_index(['k','p'])
            lines+=['',f'### {label}','','|预算|训练量|前缀|CMIM|joint|GB|KM|Tree|GB_min|U joint|U GB|D|ΔD|胜/平/负|三项同向|',
                    '|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
            for k in BUDGETS:
                for p in SIZES:
                    v=metric.loc[(k,p)]
                    r=d.loc[(k,p)]
                    b=gb.loc[(k,p)]
                    values='|'.join(f'{v[c]:.4f}' for c in ('prefix','CMIM','joint','GB','KM','Tree','GB_min'))
                    last='—' if p==100 else f'{int(r.simultaneous_seeds)}/5'
                    lines.append(f'|{k}|{p}%|{values}|{r.u_joint:+.2f}|{r.u_gb:+.2f}|{r.d:+.2f}|{r.dd:+.2f}|'
                                 f'{int(b.d_wins)}/{int(b.d_ties)}/{int(b.d_losses)}|{last}|')
    lines += ['','## 联合条件的样本支持','',
              '组数为 15 折中位数。小组覆盖是少于五条开发记录的组所覆盖的训练记录比例。未见表示测试折中没有对应训练取值组合的样本比例。子组是再加上该方法所选字段后的联合单元。']
    for branch in ('refit','locked'):
        lines += ['', '### '+('逐规模前缀' if branch=='refit' else '锁定前缀'), '',
                  '|数据|预算|训练量|joint 组数|GB 球数|joint 小组覆盖|joint 未见|joint 子组未见|GB 子组未见|GB 与 joint 同选|',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        a=support[support.branch==branch].set_index(['ds','k','p','method'])
        for ds in DATASETS:
            for k in BUDGETS:
                for p in SIZES:
                    j=a.loc[(ds,k,p,'joint')]
                    b=a.loc[(ds,k,p,'GB')]
                    lines.append(f'|{ds}|{k}|{p}%|{int(j.groups)}|{int(b.groups)}|{j.small:.2%}|{j.unseen:.2%}|'
                                 f'{j.child_unseen:.2%}|{b.child_unseen:.2%}|{int(j.match_gb)}/15|')
    (out/'tables.md').write_text('\n'.join(lines)+'\n',encoding='utf8')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('report',type=Path)
    path=parser.parse_args().report
    dec=pd.read_csv(path/'decision.csv')
    tables(pd.read_csv(path/'summary.csv'),dec,pd.read_csv(path/'partitions.csv'),path)
    curves(dec,path)
    heat(dec,path)

