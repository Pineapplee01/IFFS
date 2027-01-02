"""Offline plots of paired holdouts and score attribution."""
from pathlib import Path
import pandas as pd
D=Path('verified/boundary_AcAvj3GJ/report')
html="""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>粒球边界实验 · 交互复核</title><style>
body{max-width:1180px;margin:28px auto;padding:0 3%;font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif;color:#19344e;background:#f0f4f7}
section{padding:18px 22px;background:white;border-radius:12px;margin:16px 0;overflow:auto}
h1{font-size:27px;margin-bottom:5px}h2{font-size:18px;margin:0 0 10px}p,small{color:#556d83}b{color:#007466}strong{color:#9c4d17}
select{padding:6px 9px;border:1px solid #c1cfdd;color:inherit;border-radius:6px;font:inherit;margin:4px 10px 4px 0;background:white}
td,th{padding:6px 9px;border-bottom:1px solid #e0e8ef;text-align:right;white-space:nowrap}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
td:first-child,th:first-child{text-align:left}tr.full{background:#ddf5ec}tr.ref{background:#fff1e1}tr:hover{background:#e5f2fa}
.charts{display:grid;grid-template-columns:1fr 1fr;gap:20px}svg{width:100%;min-width:325px}text{font-size:12px;fill:#4c6580}
@media(max-width:750px){.charts{display:block}}
</style>
<h1>球间辨别与增量更新</h1>
<p>两套完整数据 · 五个分组留出 · 不同任务独立选列。图中 <b>绿色为 Full</b>，<strong>橙色为所选对照</strong>。旧 GB 对应单目标完整重建。Tree 与 Full 逐轮等容量。</p>
数据 <select id="ds"><option>Edge</option><option>X</option></select>任务 <select id="task"><option>M</option><option>B</option></select>预算 <select id="k"><option>2</option><option>3</option><option selected>5</option><option>8</option><option>12</option></select> 对照 <select id="ref"></select> 种子 <select id="seed"><option>42</option><option>123</option><option>2024</option><option>3407</option><option>7777</option></select>
<section><h2 id="title"></h2><div class="charts"><div><b>测试 Macro-F1 (%)</b><div id="f1"></div></div><div><b id="rarelabel"></b><div id="rare"></div></div></div><div id="all"></div></section>
<section><h2>入选字段和贡献 · Full</h2><p>每轮先以父球计算得分，再更新分区。E、R 是未乘权重的球间与少数类边界辨别分，S 为实际排序分。最后三列显示在当前前缀移除一个分量是否改变赢家。</p><div id="scores"></div></section>
<section><h2>固定前四字段的第五步几何干预</h2><p>保持前四字段、粒球集合及球内分数不变。Shuffle 保留目标标签及目标出现次数，RandomTarget 在目标类内重新抽取球。此表不随字段预算改变。</p><div id="nulls"></div></section>
<section><h2>固定字段序列的更新时间</h2><div id="bench"></div><small>每轮对同一字段前缀更新两种分区，计时不含选列评分和下游 RF。两种分区的球数可以不同。</small></section>
<script>
const A=SUMMARY,P=PAIRS,Z=STEPS,T=TIME,N=NULLS,Q=COST;
const get=id=>document.getElementById(id),fmt=(v,n=2)=>v==null?'—':v.toFixed(n),ks=[2,3,5,8,12];
get('ref').innerHTML=['GB','LocalInc','NoEdge','NoRare','Shuffle','NoRadius','Rebuild','Tree','TreeLocal','CART','KMeans','Local','Global','Random','LocalMatch'].map(m=>'<option>'+m+'</option>').join('');
function rows(id,head,lines,ref){get(id).innerHTML='<table><tr>'+head.split('|').map(x=>'<th>'+x+'</th>').join('')+'</tr>'+lines.map(r=>'<tr class="'+(r[0]=='Full'?'full':r[0]==ref?'ref':'')+'">'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table>'}
function plot(id,a,b,k){
let vals=a.concat(b),lo=Math.floor(Math.min(...vals)-1),hi=Math.ceil(Math.max(...vals)+1);
let x=i=>45+(ks[i]-2)*41,y=v=>224-200*(v-lo)/(hi-lo);
let p='<svg viewBox="0 0 490 262">';
for(let i=0;i<=4;i++){let v=lo+i*(hi-lo)/4;p+='<path stroke="#d5e1ea" d="M43 '+y(v)+' H460"/><text x="39" y="'+(y(v)+4)+'" text-anchor="end">'+fmt(v,1)+'</text><text text-anchor="middle" x="'+x(i)+'" y="246">'+ks[i]+'</text>'}
for(const [j,line] of [b,a].entries()){
let c=j?'#008578':'#c76c24';
p+='<polyline fill="none" stroke="'+c+'" stroke-width="2.4" points="'+line.map((v,i)=>x(i)+','+y(v)).join(' ')+'"/>';
line.forEach((v,i)=>{p+='<circle cx="'+x(i)+'" cy="'+y(v)+'" r="'+(ks[i]==k?6:3.5)+'" fill="'+c+'"><title>'+fmt(v)+'</title></circle>'})}
get(id).innerHTML=p+'</svg>'}
function render(){
let [d,t,k,r,s]=['ds','task','k','ref','seed'].map(i=>get(i).value),sel=v=>v.dataset==d&&v.task==t,a=A.filter(sel),b=P.filter(sel).find(v=>v.method==r&&v.k==k);
get('title').textContent='Full 相对 '+r+' 的差值为 '+fmt(b.delta)+' 个百分点，逐种子 '+b.wins+' 胜 '+b.ties+' 平 '+(5-b.wins-b.ties)+' 负';
get('rarelabel').textContent=t=='M'?'少数攻击类平均 F1 (%)':'攻击召回率 (%)';
for(let [id,key] of [['f1','F1'],['rare',t=='M'?'rare_F1':'attack_R']]){
let series=m=>ks.map(k=>a.find(v=>v.k==k&&v.method==m)[key]);plot(id,series('Full'),series(r),k)}
rows('all','方法|F1 ± 标准差|'+(t=='M'?'少数类 F1|少数类召回':'攻击召回|误报率')+'|Jaccard|平均球数|选择秒数',a.filter(v=>v.k==k&&!v.method.startsWith('Fixed')).sort((x,y)=>y.F1-x.F1).map(v=>{let q=Q.filter(sel).find(x=>x.k==k&&x.method==v.method);return [v.method,fmt(v.F1)+' ± '+fmt(v.sd),fmt(t=='M'?v.rare_F1:v.attack_R),fmt(t=='M'?v.rare_R:v.FPR),fmt(v.J,3),q?fmt(q.balls,1):'—',q?fmt(q.seconds,3):'—']}),r);
rows('scores','步|字段|L|E|R|S|父球→更新后|异类边|边界对|仅 L|去 E|去 R',Z.filter(sel).filter(v=>v.method=='Full'&&v.seed==s&&v.k<=k).map(v=>[v.k,v.field,...[v.L,v.E,v.R,v.score].map(x=>fmt(x,5)),v.parent_count+' → '+v.balls,v.edges,v.rare_pairs,...[v.vs_local,v.vs_noedge,v.vs_norare].map(x=>x?'改变':'相同')]));
rows('nulls','干预|试验次数|平均换边率 (%)|第五字段改变次数',N.filter(sel).map(v=>[v.mode,v.trials,fmt(v.mean_rewired*100),v.changed]));
rows('bench','种子|从根重建 (s)|增量更新 (s)|加速比',T.filter(sel).filter(v=>v.k==k).map(v=>[v.seed,fmt(v.Rebuild,3),fmt(v.Incremental,3),fmt(v.speedup)+'×']))}
document.querySelectorAll('select').forEach(e=>e.onchange=render);render();
</script></html>"""
for tag,file in [('SUMMARY','summary'),('PAIRS','paired'),('STEPS','steps'),('TIME','timing_pairs'),('NULLS','geometry_null_summary'),('COST','cost')]:
    a=pd.read_csv(D/(file+'.csv'))
    if file=='steps':a=a[a.method=='Full']
    html=html.replace('='+tag,'='+a.to_json(orient='records',double_precision=8))
(D/'explore.html').write_text(html,encoding='utf8')
