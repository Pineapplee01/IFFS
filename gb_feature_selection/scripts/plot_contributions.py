"""Plot the verified training information contributions, with no test outcomes."""
from pathlib import Path
import csv
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[1] / 'verified/natural_full'
with (root/'contributions.csv').open(encoding='utf-8') as f:
    rows = list(csv.DictReader(f))
fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True, sharey=True)
fig.subplots_adjust(left=.095,right=.96,top=.79,bottom=.16,wspace=.13,hspace=.35)
fig.text(.065,.923,'Where does the selected field gain information?',weight='bold',fontsize=19,color='#162c43')
fig.text(.065,.869,'Share of total conditional information by ranked group  /  15 outer folds per panel  /  training data only',fontsize=11,color='#395269')
for i,(ds,title) in enumerate([('Edge','Edge-IIoTset'),('X','X-IIoTID')]):
    for j,k in enumerate([5,8]):
        ax=axes[i,j]
        ax.set_title(f'{title}    /    Selection step {k}',loc='left',fontsize=12,weight='bold',color='#162c43')
        for m,col,label in [('V5','#137d71','V5'),('geometry','#c94a21','Geometry')]:
            data={}
            for r in rows:
                if r['ds']==ds and r['mode']==m and int(r['k'])==k:
                    data.setdefault((r['seed'],r['fold']),[]).append(max(0.,float(r['bits'])))
            assert len(data)==15
            single=sum(len(v)==1 for v in data.values())
            curves=[]
            for values in data.values():
                assert sum(values)>0
                share=np.cumsum(sorted(values,reverse=True)+[0.]*20)[:20]/sum(values)
                curves.append(share)
            x=np.arange(1,21)
            low,median,high=np.percentile(curves,[25,50,75],axis=0)
            ax.fill_between(x,low,high,color=col,alpha=.12)
            ax.plot(x,median,lw=2.2,color=col,ls='--' if m=='V5' else '-',label=f'{label}   ({single}/15 single-group)')
        ax.set_ylim(0,1.055);ax.set_xlim(.85,20.15)
        ax.set_xticks([1,5,10,15,20]);ax.set_yticks([0,.25,.5,.75,1],labels=['0','25%','50%','75%','100%'])
        ax.grid(axis='y',color='#e1e8ed');ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=6,colors='#395269')
        ax.legend(loc='lower right',frameon=False,fontsize=9)
fig.text(.5,.087,'Number of groups, ordered by decreasing weighted gain within each fold',ha='center',fontsize=11)
fig.text(.5,.035,'Lines show medians and bands show interquartile ranges. A single group gives 100% by construction.',ha='center',fontsize=10,color='#395269')
fig.savefig(root/'concentration.png',dpi=170)
