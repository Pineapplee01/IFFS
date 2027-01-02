"""Recreate the paired audit figure from its CSVs."""
from pathlib import Path
import csv,sys
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np
P=Path(sys.argv[1])
def load(name):
    with (P/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
perf=load('performance');inter=load('intervention');stable=load('stability')
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,
    'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#92a4b0',
    'text.color':'#143449','xtick.color':'#3f5e72','ytick.color':'#29465c','font.size':10,'pdf.fonttype':42})
fig,axes=plt.subplots(1,3,figsize=(14,7.8))
fig.subplots_adjust(left=.21,right=.97,bottom=.185,top=.79,wspace=.25)
fig.text(.045,.926,'生成与停止规则对分类、干预和区域复现的影响',weight='bold',fontsize=20)
fig.text(.045,.865,'各点表示相对原 P1-BIC 的变化。右侧为正，竖线为无变化。每个设置使用同一批训练折和留出折。',fontsize=11)
labels=[];pos=[];data=[[],[],[]];colors=[];group=[]
for t,(ds,k) in enumerate([('X',5),('X',8),('Edge',5),('Edge',8)]):
    for j,m in enumerate(['G1','G1-Tip','Dual','Dual-Tip']):
        def get(tab,metric):
            r=next(x for x in tab if x['ds']==ds and x['k']==str(k) and x['method']==m and x.get('region','mass80')=='mass80')
            return float(r[metric]) if r[metric] else np.nan
        pos.append(5*t+j)
        labels.append(m)
        colors.append(['#7289a1','#00796b','#b4581e','#763e9f'][j])
        data[0].append(get(perf,'delta'));data[1].append(get(inter,'d_gap'));data[2].append(get(stable,'mean_change'))
for i,(ax,val,title) in enumerate(zip(axes,data,['Macro-F1 变化（百分点）','高低区损失差的变化（百分点）','80% 贡献区域 Jaccard 变化'])):
    ax.set_title(title,pad=14,weight='bold',fontsize=11)
    ax.axvline(0,color='#486073',lw=1)
    ax.set_ylim(19,-1)
    ax.set_yticks(pos,labels if i==0 else ['']*len(pos))
    ax.tick_params(axis='y',length=0)
    ax.grid(axis='x',alpha=.14)
    for y in [4,9,14]:ax.axhline(y,color='#d3dfe5',lw=.85)
    mx=max(.02,np.nanmax(np.abs(val))*1.23)
    ax.set_xlim(-mx,mx)
    ax.set_xticks([-mx*.8,0,mx*.8],[f'{-mx*.8:.3f}','0',f'{mx*.8:.3f}'])
    for x,y,c in zip(val,pos,colors):
        if np.isnan(x):ax.text(0,y,'缺数据',ha='center',va='center',color='#8b5461',backgroundcolor='white')
        else:
            ax.plot([0,x],[y,y],color=c,lw=2)
            ax.scatter([x],[y],s=43,c=c,edgecolors='white',lw=.6,zorder=3)
for i,title in enumerate(['X · 5 列','X · 8 列','Edge · 5 列','Edge · 8 列']):
    axes[0].text(-.7,5*i+1.5,title,transform=axes[0].get_yaxis_transform(),va='center',weight='bold',fontsize=11)
fig.text(.045,.084,'中列仅比较双方都能等量改值的折。右列只计两种方法内均满足同前缀、同候选且区域并集非空的折对。',fontsize=10)
fig.text(.045,.045,'可用折数与折对数随设置变化，少量配对可能造成大幅波动。各比较的分母、五种子胜平负和负例见完整结果表。',fontsize=10,color='#526779')
for ext in ['png','pdf']:fig.savefig(P/('comparison.'+ext),dpi=165)
