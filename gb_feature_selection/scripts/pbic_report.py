"""Summarize exported aggregate results; no per-record data required."""
import sys,csv,json,zipfile,itertools
from pathlib import Path
from collections import Counter
from statistics import mean,median,stdev
P=Path(sys.argv[1]).resolve()
def write(name,rows):
    with (P/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as out:
        w=csv.DictWriter(out,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def med(a):return median(a) if a else None
def avg(a):return mean(a) if a else None
def group(rows,keys):
    key=lambda r:tuple(r[i] for i in keys.split())
    for v,a in itertools.groupby(sorted(rows,key=key),key):yield v,list(a)
def rowid(r):return r['ds'],r['seed'],r['fold'],r['k']
def pairid(r):return tuple(r[i] for i in ['ds','k','s','f','t','h'])
def fmt(x):return '—' if x is None else ('%.3f'%x if isinstance(x,float) else str(x))
def md(head,items):
    return '|'+head+'|\n|'+'---|'*len(head.split('|'))+'\n'+''.join('|'+'|'.join(map(fmt,t))+'|\n' for t in items)
with zipfile.ZipFile(P/'verified.zip') as z:
    assert z.testzip() is None
    main,dual=[json.loads(z.read(name+'.json')) for name in ['main','dual']]
assert len(main['rows'])==900 and len(dual['rows'])==180
allrows=[];anchors=[];seeds=[];summary=[];effects=[];stable=[];compare=[]
mainbase={rowid(r):r for r in main['rows'] if r['method']=='P1'}
for batch,data in [('main',main),('dual',dual)]:
    base={rowid(r):r for r in data['rows'] if r['method']=='P1'}
    ref={pairid(r):r for r in data['anchors'] if r['method']=='P1'}
    for key,r in base.items():
        assert all(mainbase[key][a]==r[a] for a in ('field','sha','f1','bits','balls','held_share'))
    for r in data['rows']:
        r['batch']=batch
        b=base[rowid(r)]
        for v in ('f1','rare','far'):r['d_'+v]=100*(r[v]-b[v])
        for key,v in enumerate(('high','low','random')):
            r[v]=avg([x[key] for x in r['reps']])
        r['gap']=r['high']-r['low'] if r['changed'] else None
        r['over_random']=r['high']-r['random'] if r['changed'] else None
        assert r['train']+r['test']==(820834 if r['ds']=='X' else 157800)
        allrows.append(r)
    for r in data['anchors']:r['batch']=batch;anchors.append(r)
    for (ds,k,m),a in group(data['rows'],'ds k method'):
        assert len(a)==15
        by=[]
        for (s,),b in group(a,'seed'):
            assert len(b)==3
            item=dict(batch=batch,ds=ds,k=k,method=m,seed=s,**{key:mean(t[key] for t in b) for key in ('f1','rare','far','d_f1','d_rare','d_far')})
            seeds.append(item);by.append(item)
        win=sum(r['d_f1']>1e-9 for r in by);loss=sum(r['d_f1']<-1e-9 for r in by)
        freq=Counter(r['field'] for r in a)
        summary.append(dict(batch=batch,ds=ds,k=k,method=m,f1=100*mean(t['f1'] for t in by),
            sd=100*stdev(t['f1'] for t in by),delta=mean(t['d_f1'] for t in by),wtl=f'{win}/{5-win-loss}/{loss}',
            rare=100*mean(t['rare'] for t in by),far=100*mean(t['far'] for t in by),
            changed=sum(t['field']!=base[rowid(t)]['field'] for t in a),balls=median(t['balls'] for t in a),
            single=sum(t['balls']==1 for t in a),modal=freq.most_common(1)[0][0],count=max(freq.values()),
            agree=sum(n*(n-1) for n in freq.values())/(15*14),ties=sum(t['ties']>1 for t in a),
            positive=median(t['positive'] for t in a),zero=sum(t['bits']<1e-10 for t in a)))
        if k not in (5,8) or m in ('Stop','Combined'):continue
        valid=[r for r in a if r['changed']]
        joint=[r for r in valid if base[rowid(r)]['changed']]
        same=[r for r in joint if r['field']==base[rowid(r)]['field']]
        assert all(r['changed']==base[rowid(r)]['changed'] for r in joint)
        delta=lambda x:avg([r['gap']-base[rowid(r)]['gap'] for r in x])
        effects.append(dict(batch=batch,ds=ds,k=k,method=m,n=len(valid),n_common=len(joint),n_same=len(same),
            changed=med([r['changed'] for r in valid]),high=avg([r['high'] for r in valid]),low=avg([r['low'] for r in valid]),
            random=avg([r['random'] for r in valid]),gap=avg([r['gap'] for r in valid]),win=sum(r['gap']>1e-9 for r in valid),
            win_random=sum(r['over_random']>1e-9 for r in valid),d_gap=delta(joint),d_same=delta(same),
            recovered=sum(r['recovered'] for r in a),tv=med([r['tv'] for r in a if r['tv'] is not None]),
            top_train=med([r['share'] for r in a if r['share'] is not None]),top_test=med([r['held_share'] for r in a if r['held_share'] is not None])))
        ps=[r for r in data['anchors'] if (r['ds'],r['k'],r['method'])==(ds,k,m)]
        exact=[r for r in ps if r['same_prefix'] and r['same_field']]
        for metric in ('top','mass80'):
            valid=[r for r in exact if r[metric] is not None]
            both=[r for r in valid if pairid(r) in ref and ref[pairid(r)]['same_prefix'] and ref[pairid(r)]['same_field'] and ref[pairid(r)][metric] is not None]
            stable.append(dict(batch=batch,ds=ds,k=k,method=m,region=metric,pairs=len(ps),exact=len(valid),
                median=med([r[metric] for r in valid]),overall=med([r[metric] for r in ps if r[metric] is not None]),
                common=len(both),mean_change=avg([r[metric]-ref[pairid(r)][metric] for r in both])))
for file,rows in [('folds',allrows),('anchors',anchors),('seeds',seeds),('performance',summary),('intervention',effects),('stability',stable)]:write(file,rows)
g1=P.parent/'g1_20270101_173036'/'folds.csv'
if g1.exists():
    with g1.open(encoding='utf-8-sig') as fh:
        hist={(r['ds'],int(r['seed']),int(r['fold']),int(r['k']),r['method']):r for r in csv.DictReader(fh) if int(r['p'])==100 and r['method'] in ('GB','G1')}
    for r in main['rows']:
        if r['method'] in ('P1','G1') and r['k'] in (5,8):
            old=hist[rowid(r)+('GB' if r['method']=='P1' else 'G1',)]
            assert r['field']==old['field'] and abs(r['f1']-float(old['f1']))<1e-8,(old['field'],r['field'],r['f1'],old['f1'])
            compare.append(r['f1'])
    assert len(compare)==120
audit=dict(rows=len(allrows),anchors=len(anchors),historical=len(compare),paired_baselines=60,
           repeated_swaps=sum(len(r['reps']) for r in allrows),sources=[(b['source'],b['evaluation']) for b in (main,dual)])
(P/'checks.json').write_text(json.dumps(audit,indent=2))
print(audit)
def output(items,keys):return md(keys.replace(' ','|'),[[r[x] for x in keys.split()] for r in items])
text='# P1-BIC 全量实验表\n\n[研究解读](README.md) · [逐折结果](folds.csv) · [逐种子](seeds.csv) · [同记录锚点](anchors.csv)\n\n'
text+='## 分类和选列\n\nf1、sd、rare、far 单位为百分数。delta 为相对 P1 的百分点差。wtl 为五种子的胜平负。changed 表示选择不同字段的折数，balls 为球数中位数，single 为单球折数，agree 为 105 个折对的末列一致比例。\n\n'
text+=output(summary,'batch ds k method f1 sd delta wtl rare far changed balls single agree ties zero')
text+='\n## 干预\n\nn 为满足等量实际改值的折数，changed 为改值量中位数。high、low、random 为完整留出 Macro-F1 损失百分点。win 和 win_random 分别为高区损失超过低区和随机区的折数。d_gap 为共同有效折上高低差相对 P1 的变化，d_same 进一步要求同一候选。recovered 为训练最高贡献球仍在留出并列最高的折数。tv 为贡献分布总变差中位数。\n\n'
text+=output(effects,'batch ds k method n changed high low random win win_random n_common d_gap n_same d_same recovered tv')
text+='\n## 跨折定位\n\n每组最多 90 对。exact 要求有序前缀和候选相同且共同留出区域并集非空，median 为这些折对的 Jaccard 中位数。overall 放宽字段一致要求。common 表示本方法和原方法均可比的折对数，mean_change 为其相对原方法的 Jaccard 平均变化。\n\n'
text+=output(stable,'batch ds k method region exact median overall common mean_change')
(P/'tables.md').write_text(text,encoding='utf8')

if (P/'region.json').exists():
    info=json.loads((P/'region.json').read_text())
    rr=info['rows']; assert len(rr)==120
    write('edge_changes',rr)
    totals=[]
    for (m,area),a in group(rr,'method area'):
        assert len(a)==15
        n=sum(r['n'] for r in a)
        fixed=sum(r['fixed'] for r in a);broken=sum(r['broken'] for r in a)
        net=[sum(r['fixed_class'][i]-r['broken_class'][i] for r in a) for i in range(len(info['labels']))]
        assert sum(net)==fixed-broken
        item=dict(method=m,area=area,n=n,fixed=fixed,broken=broken,net=fixed-broken,net_rate=100*(fixed-broken)/n,
            prefix_f1=100*mean(r['before'] for r in a),gain=mean(r['delta'] for r in a),
            by_class=dict(zip(info['labels'],net)))
        print(m,area,n,fixed,broken,fixed-broken,round(item['net_rate'],3),round(item['prefix_f1'],3),round(item['gain'],3),
            sorted(item['by_class'].items(),key=lambda x:-abs(x[1]))[:3])
        totals.append(item)
    for _,a in group(totals,'method'):assert sum(r['n'] for r in a)==157800*5
    write('edge_summary',totals)

