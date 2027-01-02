"""Standalone interactive comparison, no external resources."""
import json,sys
from pathlib import Path
import pandas as pd
folder=Path('verified/norm_Oqp6OKNL')/sys.argv[1]
def table(name):return pd.read_csv(folder/(name+'.csv')).to_json(orient='records',double_precision=6)
html="""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>粒球特征选择 · 预算与双任务表现</title>
<style>
body{font:15px/1.65 system-ui,"Microsoft Yahei",sans-serif;color:#173350;background:#f3f6fa;margin:auto;max-width:1200px;padding:3%}h1{font-size:29px;line-height:1.2}h2{font-size:18px}small,p{color:#52667b}select,button{border:1px solid #cdd9e5;background:white;color:inherit;border-radius:8px;font:inherit;padding:5px 12px}section,article{background:white;border-radius:15px;padding:17px;margin:16px 0;box-shadow:0 2px 9px #30415e09;overflow:auto}article{display:grid;grid-template-columns:1fr 1fr;gap:12px}svg{width:100%;min-width:330px}text{font-size:12px;fill:#556b80}table{width:100%;border-collapse:collapse;white-space:nowrap}td,th{padding:7px 10px;border-bottom:1px solid #e8edf2;text-align:right;font-variant-numeric:tabular-nums}td:first-child,th:first-child{text-align:left}tr:hover{background:#e8f5ff}.focus{background:#dff3ef}.up{color:#007f71}.down{color:#b54b27}strong{font-size:18px}span{margin-right:12px}circle{cursor:pointer} @media(max-width:820px){article{display:block}}
</style>
<h1>有限字段预算下，检测和辨别能否兼顾？</h1>
<p>同一组字段分别训练二分类 B 和完整多分类 M。纵轴为测试 Macro-F1（%），均值与样本标准差来自五个分组留出。完整标签选列的 B 结果仅用于共享子集分析。</p>
<label>数据集 <select id="ds"><option>Edge</option><option>X</option></select></label>
<label>字段预算 <select id="k"><option>2</option><option>3</option><option selected>5</option><option>8</option><option>12</option></select></label>
<label>选择方法 <select id="m"></select></label>
<section id="summary"></section><div id="legend"></div>
<article><div><h2>二分类 B</h2><div id="b"></div></div><div><h2>多分类 M</h2><div id="multi"></div></div></article>
<article><div><h2>同预算的性能分布</h2><div id="pareto"></div><small>横轴 B，纵轴 M，右上方更好。星号表示在当前完整五种子方法中没有其他方法同时不差且至少一项更好。悬停可查看方法。</small></div><div><h2>逐轮贡献的标准差比</h2><div id="ratio"></div><small>每轮跨候选计算辨别项标准差除以检测项标准差，再取五种子中位数。灰色为变换前，绿色为变换后。数值接近 1 仅表示离散程度接近。</small></div></article>
<section><h2>逐种子对照</h2><div id="pairs"></div></section>
<section><h2>同预算共享字段比较</h2><p>前缀 M、B 分别表示使用多分类、二分类标签选列。M-M 与 B-B 是独立重建的单目标选择器。J 为跨种子字段 Jaccard。仅展示五种子完整记录。</p><div id="all"></div></section>
<section><h2>归一化与消融的计算代价</h2><div id="cost"></div><p>时间为到达该预算的累计选列墙钟秒数，不含预处理与分类器。球数与加权纯度仅描述训练分区。</p></section>
<script>
const data=DATA,steps=STEPS,pairs=PAIRS,cost=COST;
const el=id=>document.getElementById(id),fixed=n=>n.toFixed(2),name=r=>r.supervision+'-'+r.method;
const colors=['#008779','#d37428','#52599b','#8c486a'],ks=[2,3,5,8,12];
const methods=[...new Set(data.map(name))].filter(m=>data.filter(r=>name(r)==m).length==10);
el('m').innerHTML=methods.map(m=>'<option>'+m+'</option>').join('');el('m').value='M-Range';
function plot(id,sets,scatter=false){
 let p=sets.flat(),xs=p.map(r=>r.x),ys=p.map(r=>r.y),lo=Math.min(...xs),hi=Math.max(...xs),l=Math.min(...ys),h=Math.max(...ys);
 if(l==h)h+=1;let x=t=>55+410*(t-lo)/(hi-lo),y=t=>236-215*(t-l)/(h-l);
 let a='<svg viewBox="0 0 500 275">';
 for(let i=0;i<=4;i++){let v=l+(h-l)*i/4;a+='<path stroke="#e2e9ef" d="M52 '+y(v)+' H470"/><text x="45" y="'+(y(v)+4)+'" text-anchor="end">'+fixed(v)+'</text>'}
 let ticks=scatter?[0,1,2,3,4].map(i=>lo+(hi-lo)*i/4):[...new Set(xs)];
 for(let v of ticks)a+='<text x="'+x(v)+'" y="259" text-anchor="middle">'+(scatter?fixed(v):v)+'</text>';
 sets.forEach((line,i)=>{let c=id=='ratio'?(i?'#008779':'#8d9bae'):colors[i];
 if(!scatter)a+='<polyline fill="none" stroke="'+c+'" stroke-width="2.2" points="'+line.map(r=>x(r.x)+','+y(r.y)).join(' ')+'"/>';
 for(let r of line)a+='<circle cx="'+x(r.x)+'" cy="'+y(r.y)+'" r="'+(r.focus?6:4)+'" fill="'+(r.color||c)+'" stroke="white"><title>'+r.label+'</title></circle>'});
 el(id).innerHTML=a+'</svg>'
}
function table(id,head,rows){el(id).innerHTML='<table><tr>'+head.split('|').map(v=>'<th>'+v+'</th>').join('')+'</tr>'+rows.map(row=>'<tr class="'+(row[0]==el('m').value?'focus':'')+'">'+row.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table>'}
function delta(v){return '<b class="'+(v>=0?'up':'down')+'">'+(v>0?'+':'')+fixed(v)+'</b>'}
function render(){
 let d=el('ds').value,k=+el('k').value,m=el('m').value,rows=data.filter(r=>r.dataset==d),now=rows.filter(r=>r.k==k),ref=now.find(r=>name(r)=='M-Raw'),r=now.find(r=>name(r)==m);
 let seed=pairs.filter(s=>s.dataset==d&&s.k==k&&name(s)==m).map(s=>{let a=pairs.find(b=>b.dataset==d&&b.k==k&&b.seed==s.seed&&name(b)=='M-Raw');return [s.seed,s.B-a.B,s.M-a.M,s.fields]});
 el('summary').innerHTML='<strong>'+m+' 相对 H-Raw</strong>　B '+delta(r.B-ref.B)+' 个百分点　M '+delta(r.M-ref.M)+' 个百分点　同种子双升 '+seed.filter(s=>s[1]>0&&s[2]>0).length+'/5';
 let keys=[...new Set([m,'M-Raw','M-M','M-mRMR'])];el('legend').innerHTML=keys.map((v,i)=>'<span style="color:'+colors[i]+'">● '+v+'</span>').join('');
 for(let t of ['B','M'])plot(t=='B'?'b':'multi',keys.map(v=>ks.map(x=>{let y=rows.find(a=>a.k==x&&name(a)==v)[t];return {x,y,focus:k==x,label:v+' k='+x+' '+fixed(y)}})));
 plot('pareto',[now.map(a=>({x:a.B,y:a.M,focus:name(a)==m,color:name(a)==m?'#d37428':a.dominated_by?'#a1b2c7':'#008779',label:name(a)+' '+fixed(a.B)+' / '+fixed(a.M)})).sort((a,b)=>a.focus-b.focus)],true);
 let z=steps.filter(a=>a.dataset==d&&'M-'+a.method==m);
 if(z.length)plot('ratio',['sd_ratio','norm_sd_ratio'].map(key=>Array.from({length:12},(_,j)=>{let y=z.filter(v=>v.k==j+1).map(r=>r[key]).sort((a,b)=>a-b)[2];return {x:j+1,y,label:fixed(y)}})));else el('ratio').innerHTML='此方法无双目标贡献。';
 table('pairs','种子|ΔB|ΔM|所选字段',seed.map(a=>[a[0],delta(a[1]),delta(a[2]),a[3]]));
 table('all','选择器|B|M|ΔB|ΔM|J|前沿',now.sort((a,b)=>b.M-a.M).map(a=>[name(a),fixed(a.B)+' ± '+fixed(a.B_sd),fixed(a.M)+' ± '+fixed(a.M_sd),delta(a.B-ref.B),delta(a.M-ref.M),fixed(a.J),a.dominated_by?'':'★']));
 table('cost','方法|选列秒|重建占比|球数|训练纯度|冲突轮数|折中轮数',cost.filter(a=>a.dataset==d&&a.k==k).map(a=>['M-'+a.method,fixed(a.seconds),fixed(100*a.rebuild_fraction)+'%',fixed(a.balls),fixed(100*a.purity)+'%',a.conflicts,a.compromise]));
}
document.querySelectorAll('select').forEach(s=>s.onchange=render);render();
</script></html>"""
for tag,name in [('DATA','E2_shared'),('STEPS','E1_steps'),('PAIRS','shared_seeds'),('COST','E1_E4_summary')]:
    html=html.replace('='+tag,'='+table(name))
(folder/'explore.html').write_text(html,encoding='utf8')
