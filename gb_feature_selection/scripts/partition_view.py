"""Offline drilldown from the matched paths and their held-out tests."""
from pathlib import Path
import json,tarfile
import pandas as pd,numpy as np
from scipy.spatial.distance import cdist
P=Path('verified/partition_lpuTcdSu')
D=P/'report'
def load(n):
    with tarfile.open(P/(n+'.tgz')) as z:
        return {e.name.removeprefix('./'):json.load(z.extractfile(e)) for e in z if e.isfile() and e.name.endswith('.json') and '/' not in e.name.removeprefix('./')}
paths=load('paths');paths.update(load('strict'))
meta={d:json.loads(Path('verified/holdout_20270101_212325',d+'.json').read_text()) for d in ['Edge','X']}
points={}
for a in paths.values():
    d,t,m,s=a['ds'],a['task'],a['method'],a['seed']
    if m in ('Global','Active'):continue
    names=meta[d]['labels'] if t=='M' else ['Normal','Attack']
    for k in [2,3,5,8,12]:
        z=a['steps'][k-1];h=np.array(z['counts']);label=h.argmax(1)
        n=h.sum(1);r=np.array(z['radii']);x=np.array(z['centers'])
        gap=cdist(x,x)-r[:,None]-r
        gap[label[:,None]==label[None,:]]=np.inf
        margin=gap.min(1)
        key=f'{d}/{t}/{k}/{m}/{s}'
        points[key]=[[int(n[i]),round(float(r[i]),5),round(float(h[i].max()/n[i]),5),names[label[i]],
            None if not np.isfinite(margin[i]) else round(float(margin[i]),5),
            ' · '.join(f'{names[j]} {h[i,j]}' for j in np.argsort(-h[i])[:3] if h[i,j])] for i in range(len(n))]
def csv(name):
    return pd.read_csv(D/(name+'.csv')).to_json(orient='records',double_precision=7)
html="""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>粒球与替代分区 · 实验诊断</title>
<style>
*{box-sizing:border-box}body{margin:32px auto;padding:0 3%;max-width:1240px;color:#173451;background:#f1f5f9;font:15px/1.62 system-ui,"Microsoft Yahei",sans-serif}
h1{font-size:27px}h2{font-size:18px;margin:4px 0 8px}small,p{color:#526579}select{padding:6px 12px;background:white;border:1px solid #b6c7da;border-radius:6px;color:inherit;margin-right:12px;font:inherit}
section{padding:17px 20px;margin:15px 0;border-radius:14px;background:white;overflow:auto}
table{width:100%;border-collapse:collapse;white-space:nowrap}td,th{text-align:right;border-bottom:1px solid #e5ebf0;padding:8px;font-variant-numeric:tabular-nums}td:first-child,th:first-child{text-align:left}
#charts{display:grid;grid-template-columns:1fr 1fr;gap:18px}.main{background:#e1f5f0}.ref{background:#fff1dc}svg{width:100%;min-width:320px}text{font:12px system-ui;fill:#48627c}circle:hover{stroke:black;stroke-width:2px}b{color:#006e68}em{color:#a85515;font-style:normal}#tip{min-height:32px;background:#eff5fa;padding:8px}
@media(max-width:800px){#charts{display:block}}
</style><h1>粒球重建能否被替代？</h1>
<p>两套完整数据 · 五种分组留出 · 各任务独立选列 · Macro-F1 百分数。B 为正常与攻击检测，M 为完整多分类。主表为五次均值，几何图可切换到单次划分。</p>
<label>数据集 <select id="d"><option>Edge</option><option>X</option></select></label>
<label>任务 <select id="t"><option>M</option><option>B</option></select></label>
<label>字段 <select id="k"><option>2</option><option>3</option><option selected>5</option><option>8</option><option>12</option></select></label>
<label>对照 <select id="m"><option>KMeans</option><option>CART</option><option>Random</option><option>LocalMatch</option><option>Local</option></select></label>
<label>种子 <select id="s"><option>42</option><option>123</option><option>2024</option><option>3407</option><option>7777</option></select></label>
<section><h2 id="intro"></h2><div id="metrics"></div><p>GB 为原始重建。Random 精确复用球大小，KMeans、CART、LocalMatch 约束分区数与最小支持度。Global 为单区，Local 自然细分。Active 与 GB 在逐轮全部候选得分上数值一致。耗时为训练选列秒数，不含几何诊断。</p></section>
<section><h2>训练分区的局部结构</h2><p>横轴为平均半径，纵轴为多数类纯度。点越大样本越多。<b>绿色</b>表示与不同多数类的区域没有半径重叠，<em>橙色</em>表示存在重叠，灰色表示无异类区域。两图使用相同坐标范围。</p>
<div id="charts"><div id="gb"></div><div id="alt"></div></div>
<div id="tip">将鼠标移到任一分区上查看细节。</div>
<small>中心和半径取自各方法自己的入选字段空间。这里是诊断散点图，不是原样本空间的二维投影。半径为平均距离，不能当作完整覆盖边界。</small></section>
<section><h2>同一组前四字段，仅替换第五步的分区</h2><div id="context"></div><p>本表始终固定五字段预算。分区几何按选入第五个字段前计算。同选次数表示与 GB 选择相同第五字段的种子数。纯度高不保证后续分类分数高。</p></section>
<script>
const A=TABLE,G=GEOM,Z=POINTS,C=CONTEXT,S=SEEDS;
const get=x=>document.getElementById(x),num=(x,n=2)=>x==null?'—':x.toFixed(n);
function table(id,t,rows,method){get(id).innerHTML='<table><tr>'+t.split('|').map(x=>'<th>'+x+'</th>').join('')+'</tr>'+rows.map(r=>'<tr class="'+(r[0]=='GB'?'main':r[0]==method?'ref':'')+'">'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table>'}
function render(){
 const [d,t,k,m,s]=['d','t','k','m','s'].map(id=>get(id).value),ds=r=>r.dataset==d&&r.task==t,match=r=>ds(r)&&r.k==k;
 const a=A.filter(r=>match(r)&&!r.method.startsWith('Context-')),b=a.find(r=>r.method==m);
 get('intro').textContent='GB 相对 '+m+' 的 F1 差值为 '+num(b.GB_minus_method)+' 个百分点，逐种子 '+b.GB_wins+' 胜 '+b.ties+' 平 '+(5-b.GB_wins-b.ties)+' 负';
 table('metrics','方法|F1 ± 标准差|少数类 F1|少数类召回|Jaccard|分区数|训练纯度 %|选列秒',a.sort((u,v)=>v.F1-u.F1).map(r=>{const z=G.find(x=>match(x)&&x.method==r.method);return [r.method,num(r.F1)+' ± '+num(r.sd),num(r.rare_F1),num(r.rare_R),num(r.J,3),num(z.balls,1),num(100*z.purity),num(z.seconds)]}),m);
 let points=v=>Z[[d,t,k,v,s].join('/')],max=Math.max(.001,...points('GB').concat(points(m)).map(p=>p[1]));
 get('tip').textContent='将鼠标移到任一分区上查看细节。';
 for(const [id,v] of [['gb','GB'],['alt',m]]){
 let list=points(v),mrow=S.find(r=>match(r)&&r.method==v&&r.seed==s);
 let html='<h2>'+v+' · '+list.length+' 个分区 · 测试 F1 '+num(mrow.F1)+'</h2><small>'+mrow.fields+'</small><svg viewBox="0 0 510 300">';
 for(let i=0;i<=4;i++){const y=262-57*i;html+='<path d="M45 '+y+' H482" stroke="#dbe5ec"/><text x="37" y="'+(y+4)+'" text-anchor="end">'+i*25+'%</text><text x="'+(48+107*i)+'" y="288" text-anchor="middle">'+num(i*max/4,3)+'</text>'}
 for(const [i,p] of list.entries()){let text=v+' #'+i+' ｜ n='+p[0]+' ｜ 半径 '+num(p[1],4)+' ｜ 纯度 '+num(p[2]*100)+'% ｜ 最小间隔 '+num(p[4],4)+' ｜ '+p[5];
 html+='<circle cx="'+(48+p[1]/max*428)+'" cy="'+(262-p[2]*228)+'" r="'+(2+Math.sqrt(p[0]/list.reduce((s,z)=>s+z[0],0))*17)+'" fill="'+(p[4]==null?'#8194a7':p[4]<0?'#db7626':'#008478')+'" fill-opacity=".61" onmouseenter="document.getElementById(&quot;tip&quot;).textContent=this.textContent"><title>'+text+'</title></circle>'}
 get(id).innerHTML=html+'</svg>'}
 const rows=C.filter(ds),avg=(a,f)=>{let z=a.filter(r=>r[f]!=null);return z.length?z.reduce((v,r)=>v+r[f],0)/z.length:null};
 table('context','分区|同选次数|F1|少数类 F1|分区数|平均半径|训练纯度 %',['GB','KMeans','CART','Random','Global'].map(v=>{let z=rows.filter(r=>r.method.replace('Context-','')==v);return [v,z.filter(r=>r.same).length+'/5',num(avg(z,'F1')),num(avg(z,'rare_F1')),num(avg(z,'balls'),1),num(avg(z,'radius'),3),num(100*avg(z,'purity'))]}),m)}
document.querySelectorAll('select').forEach(e=>e.onchange=render);render()
</script></html>"""
for key,val in [('TABLE',csv('summary')),('GEOM',csv('geometry_cost')),('POINTS',json.dumps(points,ensure_ascii=False)),('CONTEXT',csv('context')),('SEEDS',csv('seeds'))]:
    html=html.replace('='+key,'='+val)
(D/'explore.html').write_text(html,encoding='utf8')
