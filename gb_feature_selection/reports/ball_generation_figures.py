"""Report figures for the locked G1 contrasts. Values come from the verified tables."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from reports.sample_size_tables import prepare_font

INK='#173344'
MUTE='#516a77'
LINE='#dce6e7'
WARM='#ae4326'
TEAL='#007569'
BLUE='#355789'
PALE='#edf6f4'
TYPES=[('HTTP 方法或版本重复','#aa4c33'),('TCP 校验和','#dca444'),
       ('ICMP 校验和或 UDP 流编号','#007a70'),('其他字段','#8b9eaf')]


def number(x):
    return f'{x:+.2f}'.replace('-','−') if abs(x)>=.005 else '0.00'


def text(ax,x,y,s,size=11,col=INK,bold=False,align='left'):
    ax.text(x,y,s,fontsize=size,ha=align,va='center',color=col,weight='bold' if bold else 'normal')


def edge(out,s):
    methods=['GB','G1','GB_guard','G1_guard','GB_review','G1_review','joint']
    labels=['原 GB','G1 · 仅改生成','原 GB + 降权','G1 + 降权','原 GB + 复核','G1 + 复核','直接用 joint']
    fig=plt.figure(figsize=(12.8,9.9))
    fig.text(.047,.946,'Edge 第八列的选择与识别效果',fontsize=22,weight='bold',color=INK)
    fig.text(.048,.91,'每行共 15 折。彩条表示各类字段入选的折数，最右列为两类 DDoS 的互误率。',fontsize=12,color=MUTE)
    for i,(label,color) in enumerate(TYPES):
        x=[.05,.285,.476,.776][i]
        fig.add_artist(Rectangle((x,.864),.014,.014,color=color,transform=fig.transFigure))
        fig.text(x+.022,.866,label,color=INK,fontsize=11)
    for idx,p in enumerate((1,3)):
        ax=fig.add_axes([.046,.472-.387*idx,.91,.35])
        ax.set_xlim(0,35.5);ax.set_ylim(6.72,-1.62);ax.axis('off')
        text(ax,.10,-1.13,str(p)+'% 开发样本',14,TEAL,True)
        for x,name in [(14,'入选折数'),(25.4,'Macro-F1'),(29.7,'相对 GB（百分点）'),(33.8,'互误率')]:
            text(ax,x,-1.10,name,10.5,MUTE,True,'center')
        sample=s[(s.ds=='Edge')&(s.k==8)&(s.p==p)].set_index('method')
        for j,(method,label) in enumerate(zip(methods,labels)):
            r=sample.loc[method]
            if method=='G1':
                ax.add_patch(Rectangle((0,j-.49),35.5,.98,facecolor=PALE,zorder=0))
            if j in (0,2,4,6):
                ax.plot([.03,35.4],[j-.5]*2,color=LINE,lw=1)
            text(ax,.1,j,label,11,TEAL if method=='G1' else INK,method in ('GB','G1'))
            counts=[int(r.http_n),int(r.tcp_n),int(r.icmp_udp_n)]
            counts.append(15-sum(counts))
            assert r.n==15 and min(counts)>=0
            start=6.5
            for n,(_,col) in zip(counts,TYPES):
                if n:
                    ax.barh(j,n,height=.57,left=start,color=col)
                    text(ax,start+n/2,j,str(n),11,INK if col=='#dca444' else 'white',True,'center')
                    start+=n
            for x,value,color in [(25.4,f'{r.f1:.4f}',INK),(29.7,number(r.vs_gb),TEAL if r.vs_gb>.005 else WARM if r.vs_gb<-.005 else MUTE),(33.8,f'{r.pair:.2f}%',INK)]:
                text(ax,x,j,value,11,color,method=='G1','center')
    fig.text(.048,.033,'降权使用可预测性与剩余增益双条件。复核在原首选触发时切换到完整联合条件。只有原 GB 与 G1 构成生成主对比。',fontsize=10.4,color=MUTE)
    fig.savefig(out/'edge.png',dpi=160)
    plt.close(fig)


def overview(out,s):
    fig=plt.figure(figsize=(13.2,6.9))
    fig.text(.044,.91,'只改生成时，各规模的 Macro-F1 变化',fontsize=21,weight='bold',color=INK)
    fig.text(.045,.853,'每格上方是配对均值差（百分点），下方是五个种子的胜 / 平 / 负。正数表示 G1 的平均值更高。',fontsize=12,color=MUTE)
    order=[('Edge',8),('X',8),('Edge',5),('X',5)]
    for i,(col,title) in enumerate([('vs_gb','G1 相对原 GB'),('d','G1 相对 joint')]):
        ax=fig.add_axes([.044+i*.474,.16,.445,.64])
        ax.set_xlim(-1.42,5.03);ax.set_ylim(4.05,-1.42);ax.axis('off')
        text(ax,-1.38,-1.12,title,14.2,INK,True)
        for j,p in enumerate([1,3,10,30,100]):
            text(ax,j+.5,-.4,f'{p}%',11,MUTE,True,'center')
            for k,(ds,budget) in enumerate(order):
                if j==0:
                    text(ax,-1.38,k+.49,f'{ds} · {budget} 列',11,INK,True)
                r=s[(s.ds==ds)&(s.k==budget)&(s.p==p)&(s.method=='G1')].iloc[0]
                v=r[col]
                t=min(abs(v)/2.5,1)**.6
                fg=TEAL if v>0 else WARM
                a=matplotlib.colors.to_rgb(fg)
                b=matplotlib.colors.to_rgb('#eff3f5')
                tint=[v1*t+v2*(1-t) for v1,v2 in zip(a,b)]
                ax.add_patch(Rectangle((j+.018,k+.018),.964,.964,color=tint,ec='none'))
                valuecolor='white' if t>.57 else INK
                text(ax,j+.5,k+.36,number(v),13.1,valuecolor,True,'center')
                w,l=int(r[col+'_wins']),int(r[col+'_losses'])
                text(ax,j+.5,k+.705,f'{w}/{5-w-l}/{l}',10,valuecolor,False,'center')
    fig.text(.045,.083,'绿色为正，橙色为负，浅灰色为接近零。色深在绝对差 2.5 个百分点处饱和，格内保留实际差值。',fontsize=10.5,color=MUTE)
    fig.text(.045,.046,'各规模使用相同的外层测试折，并分别拟合 CMIM 前缀。胜平负以未舍入的种子差值统计。',fontsize=10.5,color=MUTE)
    fig.savefig(out/'budgets.png',dpi=160)
    plt.close(fig)

def shifts(out):
    d=pd.read_csv(out/'edge_field_summary.csv')
    fig=plt.figure(figsize=(12.9,6.85))
    fig.text(.046,.91,'重复字段降分后，哪些候选排到前面？',fontsize=20.5,color=INK,weight='bold')
    fig.text(.047,.846,'仅看原 GB 补齐 HTTP 的折。点位表示各字段在同一开发区、三种条件下的平均增益，单位为 bit。',fontsize=11.7,color=MUTE)
    for i,(color,marker,title) in enumerate([(BLUE,'o','原 GB'),(TEAL,'D','G1'),(WARM,'s','完整联合条件')]):
        ax=fig.add_axes([.046+i*.198,.746,.18,.071])
        ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis('off')
        ax.scatter([.06],[.49],s=70,c=color,marker=marker)
        text(ax,.17,.48,title,11,INK,True)
    for i,p in enumerate([1,3]):
        ax=fig.add_axes([.165+i*.475,.244,.333,.404])
        ax.set_xlim(-.016,.574);ax.set_ylim(2.60,-.65)
        ax.set_xticks(np.arange(0,.6,.1))
        ax.set_yticks([0,1,2],['HTTP 重复列','TCP 校验和','joint 首选'])
        ax.tick_params(axis='both',length=0,pad=7,labelsize=10.8)
        ax.spines[:].set_visible(False);ax.grid(axis='x',lw=.9,color=LINE);ax.set_axisbelow(True)
        ax.set_title(f'{p}% 开发样本',loc='left',fontsize=14.6,pad=20,color=INK,weight='bold')
        for j,r in enumerate(('GB','tcp','joint')):
            row=d[(d.subset=='original_http')&(d.p==p)&(d.role==r)].iloc[0]
            ax.plot([row.GB,row.G1],[j,j],lw=2.5,color='#c0cfd5',zorder=1)
            ax.scatter([row.GB],[j],s=66,c=BLUE,marker='o',zorder=3)
            ax.scatter([row.G1],[j],s=72,c=TEAL,marker='D',zorder=4)
            ax.scatter([row.joint],[j+.18],s=43,c=WARM,marker='s',zorder=2)
            gap=max(0.,(.082-abs(row.GB-row.G1))/2)
            text(ax,row.GB+gap,j-.25,f'{row.GB:.3f}',9.6,BLUE,False,'center')
            text(ax,row.G1-gap,j-.25,f'{row.G1:.3f}',9.6,TEAL,True,'center')
    fig.text(.046,.10,'两档各 12 折。1% 档有 1 折已将 TCP 校验和纳入前缀，该字段的均值只计剩余 11 折。目标列按每折的 joint 首选确定。',fontsize=10.5,color=MUTE)
    fig.text(.046,.055,'蓝点与绿点使用不同分区。橙色方点给出相同候选在完整离散前缀下的分数。各规模的拟合样本和前缀可能不同。',fontsize=10.5,color=MUTE)
    fig.savefig(out/'ranking.png',dpi=160)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    folder=p.parse_args().folder
    prepare_font()
    s=pd.read_csv(folder/'summary.csv')
    edge(folder,s)
    overview(folder,s)
    shifts(folder)

