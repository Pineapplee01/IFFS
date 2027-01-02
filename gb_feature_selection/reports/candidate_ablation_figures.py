"""Static views of the prespecified Edge probes and X counterexample."""
from pathlib import Path
from argparse import ArgumentParser
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from reports.sample_size_tables import prepare_font

INK='#152f42'; MUTED='#476171'; LIGHT='#dce6e9'; GB='#476987'; GUARD='#b94f27'
REVIEW='#00776b'; JOINT='#505392'; OTHER='#dbe3e5'
COLORS=[GB,GUARD,REVIEW,JOINT]
ORDER=['GB','GB_guard','GB_review','joint']
LABELS=['原 GB','重复候选降权','触发后 joint 复核','直接用 joint']


def label(x):
    return f'{x:+.2f}' if abs(x)>.005 else '0.00'


def cleanup(a):
    a.spines[:].set_visible(False)
    a.tick_params(axis='both',which='both',length=0,labelsize=10,pad=6)
    a.grid(axis='x',color=LIGHT,lw=.7,zorder=0)
    a.set_axisbelow(True)


def edge(out,s,f):
    fig,ax=plt.subplots(2,3,figsize=(14.6,8.0),gridspec_kw={'width_ratios':[1.1,1,1.13]})
    fig.subplots_adjust(left=.165,right=.966,bottom=.137,top=.733,wspace=.26,hspace=.40)
    fig.text(.04,.914,'Edge 第八列  |  去掉重复字段后，哪个候选补上空位？',size=20,weight='bold',color=INK)
    fig.text(.04,.86,'每格代表一个外层折，按种子与折号排列。同一折内，四种方法共用前七列。',size=11.2,color=MUTED)
    for x,cl,cap in [(.04,GUARD,'HTTP 重复'),(.179,REVIEW,'ICMP 或 UDP 字段'),(.364,OTHER,'其他字段')]:
        fig.add_artist(Rectangle((x,.806),.013,.019,color=cl,transform=fig.transFigure))
        fig.text(x+.019,.805,cap,color=INK,size=10.3)
    fig.text(.545,.805,'互误率越低越好，Macro-F1 加列收益越高越好。',size=10.5,color=MUTED)
    for i,p in enumerate([1,3]):
        v=s.query("ds=='Edge' and p==@p and k==8").set_index('method')
        for j,a in enumerate(ax[i]):
            a.set_ylim(3.7,-.68);a.set_yticks(range(4),LABELS if j==0 else ['']*4)
            cleanup(a)
            title=[f'{p}% 训练量   /   入选字段','两类 DDoS 互误率（%）','Macro-F1 加列收益（百分点）'][j]
            a.set_title(title,loc='left',pad=10,color=INK,weight='bold',size=12)
            for m,method in enumerate(ORDER):
                row=v.loc[method]
                if j==0:
                    part=f.query("ds=='Edge' and p==@p and k==8 and method==@method").sort_values(['seed','fold'])
                    assert len(part)==15
                    for b,t in enumerate(part.itertuples()):
                        a.add_patch(Rectangle((b+.16*(b//3),m-.26),.88,.52,
                                      color=GUARD if t.http else REVIEW if t.icmp_udp else OTHER,lw=0))
                    a.set_xlim(-.15,15.96);a.set_xticks([]);a.grid(False)
                    a.tick_params(axis='y',labelsize=11,pad=9)
                else:
                    x=row.pair if j==1 else row.u
                    a.hlines(m,0,x,color=COLORS[m],lw=3.1,alpha=.82,zorder=2)
                    a.scatter([x],[m],s=60,color=COLORS[m],zorder=4,edgecolor='white',linewidth=.7)
                    lbl=f'{x:.2f}' if j==1 else label(x)
                    a.annotate(lbl,(x,m),xytext=(7 if x>=0 else -7,0),textcoords='offset points',
                           ha='left' if x>=0 else 'right',va='center',color=COLORS[m],size=10.3,weight='bold')
                    if j==1:
                        a.set(xlim=(-1.3,62.5),xticks=[0,10,20,30,40,50])
                    else:
                        a.set(xlim=(-2.7,10.5),xticks=[-2,0,2,4,6,8,10])
                        if m==0:a.axvline(0,color='#8ba0a8',lw=1)
    fig.text(.04,.065,'HTTP 重复指补齐请求方法和版本这一对。绿色格表示选中 icmp.checksum 或 udp.stream。互误率只计算两类攻击之间的相互误判。',size=10.2,color=MUTED)
    fig.savefig(out/'edge.png',dpi=158)
    plt.close(fig)


def signals(out,s,f,r):
    fig,axes=plt.subplots(1,2,figsize=(14,6.9),gridspec_kw={'width_ratios':[1.0,1.2]})
    fig.subplots_adjust(left=.083,right=.96,bottom=.24,top=.75,wspace=.27)
    fig.text(.047,.905,'哪些高相关字段仍然值得保留？',size=20,color=INK,weight='bold')
    fig.text(.047,.837,'左图看开发区内部两项冗余信号。右图看 X 的外层预测结果，全部方法使用同一份七字段前缀。',size=11.5,color=MUTED)
    a,b=axes
    a.set_title('1% 和 3% 档   /   原 GB 首选字段',loc='left',color=INK,size=12.5,weight='bold',pad=11)
    v=r.query("k==8 and p in [1,3]")
    a.fill_between([0,3],0,10,color='#fbe9dd',alpha=.95,zorder=0)
    for kind,cl,marker,lab in [('HTTP pair',GUARD,'o','Edge · HTTP 重复'),('Des_port',REVIEW,'D','X · 目的端口')]:
        q=v[v.base_type==kind]
        a.scatter(q.orig_e*100,q.orig_r*100,s=53,facecolor=cl,alpha=.78,
                  edgecolor='white',linewidth=.7,label=f'{lab}（{len(q)} 折）',marker=marker,zorder=3)
    a.axvline(3,ls='--',lw=1,c=GUARD);a.axhline(10,ls='--',lw=1,c=GUARD)
    a.text(.25,10.55,'剩余增益上限 10%',size=9.6,color=GUARD)
    a.text(3.24,7.93,'复制错误率上限 3%',size=9.5,color=GUARD)
    a.set(xlim=(-.28,12),ylim=(-.42,12),xticks=[0,2,3,4,6,8,10,12],yticks=[0,2,4,6,8,10,12])
    a.set_xlabel('用一个已选字段预测候选分箱的错误率（%）',labelpad=9)
    a.set_ylabel('加回控制字段后剩余增益的比例（%）',labelpad=6)
    b.set_title('X 第八列   /   相对 joint 的 Macro-F1 差（百分点）',loc='left',color=INK,size=12.5,weight='bold',pad=11)
    b.axhline(0,lw=1.2,color='#8ba0a8',zorder=1)
    for m,cl,mark,lab in [('GB_guard',REVIEW,'o','原 GB、联合降权及复核'),('GB_res',GUARD,'s','仅剩余增益'),('GB_min',GB,'^','逐列最小值')]:
        q=s.query("method==@m and k==8 and ds=='X'").sort_values('p')
        b.plot(range(5),q.d,marker=mark,lw=2.3,color=cl,markersize=7,label=lab,zorder=4)
        if m=='GB_guard':
            for i,y in enumerate(q.d):
                offset={1:16,2:-17}.get(i,0)
                b.annotate(label(y),(i,y),xytext=(offset,10),textcoords='offset points',ha='center',size=10,color=cl,weight='bold')
    b.set(xlim=(-.22,4.22),ylim=(-.53,1.95),xticks=range(5),xticklabels=['1%','3%','10%','30%','100%'])
    b.set_xlabel('训练比例（等距列出各档）',labelpad=9)
    for ax in axes:
        cleanup(ax)
        ax.grid(axis='y',lw=.7,color=LIGHT)
        ax.legend(loc='upper center',fontsize=9.4,frameon=False,bbox_to_anchor=(.5,-.20),ncol=3,
                  handletextpad=.45,columnspacing=1.3)
    fig.text(.047,.039,'左图只展示两类关注字段，点可重叠。着色区域标出两项上限，实际触发还需满足样本支持、全局众数错误率和相对改善要求。',size=10.1,color=MUTED)
    fig.savefig(out/'signals.png',dpi=158)
    plt.close(fig)


if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('out',type=Path)
    out=ap.parse_args().out
    prepare_font()
    s,f,r=[pd.read_csv(out/(n+'.csv')) for n in ('summary','folds','ranking')]
    edge(out,s,f)
    signals(out,s,f,r)

