"""Render the two primary, paired, repeated-CV comparisons locally."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
p=Path(sys.argv[1])
s=pd.read_csv(p/'summary.csv')
s=s[(s.protocol=='cv3') & (s.model=='RF')].copy()
for font in ['Microsoft YaHei','Noto Sans CJK SC','SimHei']:
    if font in {f.name for f in font_manager.fontManager.ttflist}:
        plt.rcParams['font.family']=font
        break
plt.rcParams['axes.unicode_minus']=False
pal={'MI':'#66758a','CMIM':'#2473b8','V5':'#008468','geometry':'#cb5321'}
names={'MI':'全局 MI','CMIM':'CMIM','V5':'监督粒球 V5','geometry':'几何粒球'}
fig,axes=plt.subplots(2,2,figsize=(12,7.65))
fig.subplots_adjust(top=.80,left=.085,right=.97,bottom=.14,wspace=.20,hspace=.38)
fig.text(.065,.941,'相同字段预算下的检测性能',fontsize=21,weight='bold',color='#162c43')
fig.text(.065,.888,'随机森林  /  5 个种子 × 分组三折  /  每个种子先取三折均值',fontsize=11,color='#455972')
for i,(ds,title) in enumerate([('X','X-IIoTID · 19 类'),('Edge','Edge-IIoTset · 15 类')]):
    d=s[s.ds==ds]
    for j,(metric,label) in enumerate([('macro_f1','Macro-F1 ↑'),('normal_far','正常流量误报率 ↓')]):
        ax=axes[j,i]
        if j==0:ax.set_title(title,fontsize=14,pad=10,weight='bold')
        ax.spines[['top','bottom','right','left']].set_visible(False)
        ax.grid(axis='y',color='#dfe5ec',lw=.7)
        ax.tick_params(length=0,pad=6,labelsize=10,colors='#324860')
        ax.set_ylabel(label,fontsize=11)
        ax.set_xticks([2,3,5,8,12])
        ax.axvline(5,color='#cbd3dd',zorder=0,lw=1.2)
        for m in pal:
            a=d[d['mode']==m].sort_values('k',key=lambda col:col.astype(int))
            ax.plot(a.k.astype(int),a[metric],label=names[m],lw=2.1,color=pal[m],
                linestyle='--' if m=='V5' else '-',marker={'MI':'D','CMIM':'o','V5':'x','geometry':'s'}[m],ms=6)
        ax.axhline(float(d[d['mode']=='all'][metric].iloc[0]),color='#243244',lw=1.3,ls=':',label='全部有效字段')
        if j:ax.set_xlabel('原始字段预算')
        if metric=='normal_far':ax.set_ylim(bottom=0)
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='lower center',ncol=5,frameon=False,bbox_to_anchor=(.5,.018))
fig.savefig(p/'budgets.png',dpi=170,facecolor='white')
