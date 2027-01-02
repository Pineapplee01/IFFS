"""Render aggregate-only feature-space diagrams and runtime charts."""
from pathlib import Path
import sys,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.ticker import MaxNLocator

dest=Path(sys.argv[1])
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],
                    'axes.unicode_minus':False,'font.size':10,'pdf.fonttype':42,
                    'axes.spines.top':False,'axes.spines.right':False,
                    'axes.edgecolor':'#a6bbc5','text.color':'#142f46','axes.labelcolor':'#345169',
                    'xtick.color':'#45647a','ytick.color':'#45647a'})
palette=['#dcebef','#ffe1b5','#a7d8ce','#cec9ec','#fac1b4','#bed9f3','#ead1dc','#d7e7ae']
def save(fig,key):
    fig.savefig(dest/(key+'.png'),dpi=180,facecolor='white')
    fig.savefig(dest/(key+'.pdf'),facecolor='white')
    plt.close(fig)

def heading(fig,title,sub):
    fig.text(.06,.945,title,fontsize=19,weight='bold')
    fig.text(.06,.90,sub,fontsize=11,color='#48677c')

def diagram():
    data=json.loads((dest/'space.json').read_text())
    fig,axs=plt.subplots(2,4,figsize=(15,8.7))
    fig.subplots_adjust(left=.065,right=.975,bottom=.132,top=.81,hspace=.56,wspace=.285)
    heading(fig,'粒球怎样划分已选特征空间？','选择第三个字段之前  /  种子 42 · 第一折训练集  /  每行使用相同的两个输入维度，按真实二均值中心绘制路由边界')
    for row,r in enumerate(data):
        points=np.array(r['points'])
        assert points[:,2].sum()==r['n']
        for col,(mode,title) in enumerate([('gain','V5 纯度增益'),('bic','BIC 首次二分'),('bic','BIC 深度 3'),('bic','BIC 最终划分')]):
            ax=axs[row,col]
            nodes=r['trees'][mode]['nodes']
            depth=[100,1,3,100][col]
            polygons=[]
            def clip(poly,u,b):
                result=[]
                for a,c in zip(poly,poly[1:]+poly[:1]):
                    v,w=a@u-b,c@u-b
                    if v<=0: result.append(a)
                    if (v<=0)!=(w<=0): result.append(a+(c-a)*v/(v-w))
                return result
            def walk(i,h,poly):
                node=nodes[i]
                if isinstance(node,int) or h==depth:
                    polygons.append(poly)
                    return
                a,b,l,rr=node
                x,y=np.array(a),np.array(b)
                u=2*(y-x); limit=y@y-x@x
                walk(l,h+1,clip(poly,u,limit)); walk(rr,h+1,clip(poly,-u,-limit))
            walk(0,0,list(np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.]])))
            for i,poly in enumerate(polygons):
                if len(poly)>2: ax.fill(*np.array(poly).T,fc=palette[(i*3)%8],ec='#56798c',lw=.82)
            ax.scatter(*points[:,:2].T,s=5+3.3*np.log10(points[:,2])**2,c='#13334f',edgecolors='white',lw=.42,zorder=4)
            ax.set(xlim=(-.035,1.035),ylim=(-.035,1.035),xticks=[0,.5,1],yticks=[0,.5,1],
                   xlabel=r['fields'][0],ylabel=r['fields'][1] if col==0 else '')
            ax.set_title(f'{title}  ·  {len(polygons)} 球',fontsize=11,pad=9,fontweight='bold')
            if not col: ax.text(0,1.19,('X-IIoTID' if not row else 'Edge-IIoTset')+f"   n = {r['n']:,}",transform=ax.transAxes,fontsize=12,color='#006e69',weight='bold')
    fig.text(.06,.055,'横纵轴为训练折归一化编码。深色点按 1/150 网格汇总，面积随样本量的对数增大。底色表示路由区域，颜色循环使用。',fontsize=10)
    fig.text(.06,.021,'空白样本区也有路由边界。类别编码的距离受词表顺序影响，区域面积不代表样本占比。',fontsize=10,color='#526c7c')
    save(fig,'space2d')

def projection(rows):
    for k in [5,8]:
        fig,axs=plt.subplots(2,4,figsize=(15,8.6))
        fig.subplots_adjust(left=.07,right=.967,bottom=.133,top=.81,hspace=.58,wspace=.29)
        heading(fig,f'选择第 {k} 个字段时的粒球生成过程','P1-BIC  /  种子 42 · 第一折  /  先在完整前缀的离散编码空间建球，再用同一训练折的主成分投影展示各层')
        for i,ds in enumerate(['X','Edge']):
            r=next(a for a in rows if a['ds']==ds and a['k']==k and a['mode']=='P1-BIC' and 'projection' in a)
            p=r['projection']
            for j,(ax,lev) in enumerate(zip(axs[i],p['levels'])):
                arr=np.array(lev['cells'])
                assert arr[:,2].sum()==r['train']
                x,y=arr[:,0]//100,arr[:,0]%100
                colors=['#df531f' if n==lev['top'] and j else ['#17668b','#308c82','#7961a9','#2a4159','#b8973a'][n%5] for n in arr[:,1]]
                ax.scatter((x+.5)/100*p['span'][0]+p['origin'][0],(y+.5)/100*p['span'][1]+p['origin'][1],
                           c=colors,s=6+4*np.log10(arr[:,2])**2,edgecolors='white',lw=.32,alpha=.85)
                ax.set_facecolor('#f4f7f9')
                ax.set_title(['根节点','首次二分','深度 3','终止时'][j]+f"  ·  {lev['groups']} 球",fontweight='bold',fontsize=11)
                ax.set_xlabel(f"PC1  ({p['variance'][0]:.1%})")
                if not j:
                    ax.set_ylabel(f"PC2  ({p['variance'][1]:.1%})")
                    ax.text(0,1.19,ds+'    '+r['fields'][-1]+f"    |    最高贡献球占 {r['share']:.1%}",transform=ax.transAxes,weight='bold',fontsize=12,color='#006e69')
                ax.xaxis.set_major_locator(MaxNLocator(5))
        fig.text(.06,.057,'橙色标出最终贡献最高的球及其祖先。每格按占比最大的节点着色，点面积随格内样本量的对数增大，其他颜色循环使用。',fontsize=10)
        fig.text(.06,.022,'投影可能重叠，未在二维平面重新聚类。PC1 和 PC2 括号内分别为解释方差比。',color='#526c7c')
        save(fig,'projection'+str(k))
diagram()
if (dest/'regions').is_dir():
    projection([r for p in (dest/'regions').glob('*_42_1_*.json') for r in json.loads(p.read_text())])
import csv
def table(file):
    with (dest/file).open(encoding='utf-8-sig') as fh: return list(csv.DictReader(fh))
def costs():
    data=table('costs.csv')
    fig,axs=plt.subplots(2,3,figsize=(13.6,8))
    fig.subplots_adjust(left=.085,right=.965,top=.802,bottom=.15,hspace=.5,wspace=.31)
    heading(fig,'选择预算增加时，时间花在哪里？','单线程选择时间中位数（秒）    /    同一批次的 a100 CPU 结果    /    左列为 15 折，中、右列为种子 42 的三折')
    for i,ds in enumerate(['X','Edge']):
        valid=[r for r in data if r['ds']==ds and r['leaf']=='32']
        for j,(x,title) in enumerate([('k','特征预算'),('pct','训练样本比例（%）'),('d','实际候选字段数')]):
            ax=axs[i,j]
            series=[('V5','seconds','V5 总时间','#123e60'),('V5','build','建球及路由','#d96629'),
                    ('V5','score','候选评分','#008074')]
            if not j: series.append(('CMIM','seconds','CMIM 总时间','#8667aa'))
            for mode,col,label,color in series:
                a=[r for r in valid if r['mode']==mode and
                   ((not j and r['pct']=='100' and r['d_limit']=='0') or
                    (j==1 and r['seed']=='42' and r['d_limit']=='0' and r['k']=='5') or
                    (j==2 and r['seed']=='42' and r['pct']=='100' and r['k']=='5' and (ds=='X' or r['d_limit']!='40')))]
                if j==2 and ds=='Edge':
                    a=[dict(r,d='38') if r['d_limit']=='0' else r for r in a]
                keys=sorted(set(int(r[x]) for r in a))
                ys=[np.median([float(r[col]) for r in a if int(r[x])==u]) for u in keys]
                ax.plot(keys,ys,marker='o',ms=4,lw=1.9,label=label,color=color)
            ax.grid(axis='y',alpha=.2)
            ax.set_ylim(bottom=0)
            if j==1: ax.set_xscale('log')
            ax.set_xticks(keys,[str(u) if not (j==2 and ds=='Edge' and u==38) else '35–38' for u in keys])
            ax.set_xlabel(title)
            if j==0: ax.set_ylabel(('X-IIoTID' if i==0 else 'Edge-IIoTset')+'  /  秒',fontweight='bold')
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.88),ncol=4,frameon=False)
    fig.text(.06,.044,'中、右列固定选 5 个字段。训练比例用对数横轴。各阶段分别取中位数，之和可能与总时间略有差异。Edge 的 40 列请求已并入可用全集展示。',fontsize=9.6)
    save(fig,'cost_scaling')
if (dest/'costs.csv').exists(): costs()


template=Path(__file__).with_name('e123_view.html').read_text(encoding='utf8')
(dest/'explore.html').write_text(template.replace('__SPACE__',(dest/'space.json').read_text()),encoding='utf8')

