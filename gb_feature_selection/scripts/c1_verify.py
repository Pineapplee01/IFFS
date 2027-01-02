"""C1 independent integrity and metric verification, using only the Python stdlib."""
from collections import Counter, defaultdict
import argparse
import csv
import gzip
import hashlib
import json
from math import isclose
from pathlib import Path
from statistics import mean, stdev


def rows(out,table):
    with (out/(table+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)


def check(a,b):
    if not isclose(float(a),float(b),abs_tol=1e-9,rel_tol=0):
        raise ValueError((a,b))


def digest(obj):
    return hashlib.sha256(json.dumps(obj,ensure_ascii=False).encode()).hexdigest()


def key(r):
    return r['ds'],int(r['p']),int(r['k']),r['method']


def metrics(cm,rare,labels):
    tp=[x[i] for i,x in enumerate(cm)]
    n=[sum(x) for x in cm]
    fp=[sum(col)-a for col,a in zip(zip(*cm),tp)]
    fn=[x-y for x,y in zip(n,tp)]
    f1=mean([2*t/max(1,2*t+f+l) for t,f,l in zip(tp,fp,fn)])
    result=dict(f1=f1,far=100*fn[0]/n[0],rare=100*mean(tp[i]/n[i] for i in rare if n[i]))
    if 'DDoS_UDP' in labels:
        i=labels.index('DDoS_UDP')
        j=labels.index('DDoS_ICMP')
        result['pair']=100*(cm[i][j]+cm[j][i])/(n[i]+n[j])
    return result


def verify(src,out):
    checks=json.loads((out/'checks.json').read_text(encoding='utf8'))
    assert checks['source_sha256']==hashlib.sha256(src.read_bytes()).hexdigest()
    data=json.loads(gzip.decompress(src.read_bytes()))
    assert checks['done']==data['done.json'] and checks['config']==data['config.json']
    assert not checks['config']['smoke']
    audit=json.loads((src.parent/'audit_c1.json').read_text(encoding='utf8'))
    assert audit['frozen']==digest(data['frozen.json'])
    for name,n in checks['rows'].items():
        assert sum(1 for _ in rows(out,name))==n
    per_seed=defaultdict(list)
    counts=defaultdict(Counter)
    allrows={(key(t),int(t['seed']),int(t['fold'])):t for t in rows(out,'folds')}
    assert len(allrows)==6000
    p1models=0
    for base,ent in data['folders'].items():
        rec=ent['choices']
        assert digest(rec)==data['frozen.json'][base]
        ds,p,seed,fold=[rec[x] for x in ('ds','p','seed','fold')]
        all_m={}
        for tag,model in ent['models'].items():
            all_m[tag]=metrics(model['cm'],ent['rare'],checks['config']['data'][ds]['labels'])
            assert [sum(z) for z in model['cm']]==ent['counts']
            p1models+=int(model['prior'])
        for budget,c in rec['cases'].items():
            links=ent['links'][budget]
            fields={m:v['field'] for m,v in c['methods'].items()}
            assert len(fields)==len(links)==20
            for method,tag in links.items():
                ident=(ds,p,int(budget),method)
                row=allrows.pop((ident,seed,fold))
                field=fields[method]
                assert row['field']==(field or '') and row['tag']==tag
                score=all_m[tag].copy()
                for other,col in [('GB','vs_gb'),('joint','d'),('prefix','u')]:
                    score[col]=100*(score['f1']-all_m[links[other]]['f1'])
                for col,value in score.items():
                    check(value,row[col])
                per_seed[ident,seed].append(score)
                if field:
                    http=('http.request.method','http.request.version')
                    pfx=c['prefix']
                    near=ent['held'][budget][field]
                    cop=(near['err']*100<=3*near['n'] and 10*near['err']<=near['mode']
                         and near['mode']*20>=near['n'] and 10*near['support']>=9*near['n'])
                    counts[ident].update(http_n=int(field in http and set(http)<=set(pfx+[field])),
                        icmp_udp_n=int(field in ('icmp.checksum','udp.stream')),
                        near_n=int(cop),match_gb_n=int(field==fields['GB']),
                        match_joint_n=int(field==fields['joint']))
    assert not allrows and p1models==checks['done']['matched_p1']
    seed_rows={(key(t),int(t['seed'])):t for t in rows(out,'seeds')}
    summary={key(t):t for t in rows(out,'summary')}
    assert len(summary)==400
    for ident,t in summary.items():
        av=defaultdict(list)
        for seed in data['config.json']['seeds']:
            group=per_seed.pop((ident,seed))
            assert len(group)==3
            s=seed_rows.pop((ident,seed))
            for col in group[0]:
                val=mean(a[col] for a in group)
                check(s[col],val)
                av[col].append(val)
        for col,items in av.items():
            check(t[col],mean(items))
            check(t[col+'_sd'],stdev(items))
        for col in ('d','vs_gb','u'):
            check(t[col+'_wins'],sum(x>1e-10 for x in av[col]))
            check(t[col+'_losses'],sum(x< -1e-10 for x in av[col]))
        for name,n in counts[ident].items():
            check(t[name],n)
    assert not per_seed and not seed_rows
    for col,diff in [('contribution_vs_gb','vs_gb'),('contribution_vs_joint','d')]:
        actual=Counter()
        for t in rows(out,'class_summary'):
            actual[key(t)]+=float(t[col])
        for ident,v in actual.items():
            check(v,summary[ident][diff])
    print('Verified 150 frozen inputs, 6000 decisions, 2000 seed records, 400 summaries,',
          p1models,'P1 models, class sums, pair errors and copy counts.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    if not __debug__:
        p.error('Run with assertions enabled')
    verify(a.source,a.out)

