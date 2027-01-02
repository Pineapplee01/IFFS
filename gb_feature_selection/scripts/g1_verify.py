"""Recount G1 metrics and ranks from the two exports without pandas or the report generator."""
from collections import Counter,defaultdict
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean,stdev
from scripts.c1_verify import check, digest, metrics, rows, key

EPS=1e-10
REFS={'GB':'vs_gb','GB_guard':'vs_guard','G1':'vs_g1','GB_review':'vs_review',
      'joint':'d','CMIM':'vs_cmim','prefix':'u','KM':'vs_km','Tree':'vs_tree','KM1':'vs_km1','Tree1':'vs_tree1'}


def verify(source,out):
    summary=json.loads((out/'checks.json').read_text(encoding='utf8'))
    assert summary['source_sha256']==hashlib.sha256(source.read_bytes()).hexdigest()
    data=json.loads(gzip.decompress(source.read_bytes()))
    cfg=data['config.json']
    assert cfg==summary['config'] and summary['done']==data['done.json']
    old=Path(cfg['c1'])/'derived.json.gz'
    prior=json.loads(gzip.decompress(old.read_bytes()))
    allfolds={(key(t),int(t['seed']),int(t['fold'])):t for t in rows(out,'folds')}
    r={(v['ds'],int(v['p']),int(v['seed']),int(v['fold']),int(v['k'])):v for v in rows(out,'ranks')}
    assert len(allfolds)==summary['done']['records'] and len(r)==summary['done']['prefixes']
    counts=defaultdict(Counter)
    obs=defaultdict(list)
    c1=p1=0
    for base,entry in data['folders'].items():
        rec=entry['choices']
        assert digest(rec)==data['frozen.json'][base] and rec['c1_digest']==prior['frozen.json'][base]
        ds,p,s,f=(rec[a] for a in ('ds','p','seed','fold'))
        perf={}
        for tag,model in entry['models'].items():
            assert list(map(sum,model['cm']))==entry['counts']
            perf[tag]=metrics(model['cm'],entry['rare'],cfg['data'][ds]['labels'])
            p1+=int(model['prior'])
            if tag in prior['folders'][base]['models']:
                assert prior['folders'][base]['models'][tag]['cm']==model['cm']
                c1+=1
        for k,case in rec['cases'].items():
            common=(ds,p,int(k))
            path=r.pop((ds,p,s,f,int(k)))
            prev=prior['folders'][base]['choices']['cases'][k]
            links=entry['links'][k]
            fields=case['candidates']
            picks={m:d['field'] for m,d in case['methods'].items()}
            assert len(picks)==len(links)==21
            for fam,part in [('GB',prev),('G1',case)]:
                v=part['full'][fam]['fit']
                w=next(i for i,x in enumerate(v) if x>=max(v)-EPS)
                assert picks[fam]==fields[w]
                for name,targets in [('joint',[picks['joint']]),('target',['icmp.checksum','udp.stream']),
                                      ('tcp',['tcp.checksum']),('http',['http.request.method','http.request.version'])]:
                    scores=[x for x,u in zip(v,fields) if u in targets]
                    if scores:
                        check(1+sum(float(x)>max(scores)+EPS for x in v),path[name+'_rank_'+fam])
            check(path['interaction'],100*(perf[links['G1_guard']]['f1']-perf[links['GB_guard']]['f1']-
                                           perf[links['G1']]['f1']+perf[links['GB']]['f1']))
            for method,tag in links.items():
                ident=common+(method,)
                row=allfolds.pop((ident,s,f))
                field=picks[method]
                assert row['tag']==tag and row['field']==(field or '')
                vals=perf[tag].copy()
                for other,name in REFS.items():
                    vals[name]=100*(vals['f1']-perf[links[other]]['f1'])
                for col,v in vals.items():
                    check(v,row[col])
                obs[ident,s].append(vals)
                if not field:
                    continue
                top=entry['held'][k][field]
                near=(top['support']*10>=9*top['n'] and top['mode']*20>=top['n'] and
                      top['err']*100<=3*top['n'] and top['err']*10<=top['mode'])
                http={'http.request.method','http.request.version'}
                counts[ident].update(http_n=int(field in http and http<=set(case['prefix']+[field])),
                    tcp_n=int(field=='tcp.checksum'),icmp_udp_n=int(field in ('icmp.checksum','udp.stream')),
                    port_n=int(field=='Des_port'),process_n=int(field=='Avg_num_Proc/s'),near_n=int(near),
                    match_gb_n=int(field==picks['GB']),match_joint_n=int(field==picks['joint']))
    assert not allfolds and not r and p1==summary['done']['matched_p1'] and c1==summary['done']['matched_c1']
    srows={(key(v),int(v['seed'])):v for v in rows(out,'seeds')}
    allrows={key(v):v for v in rows(out,'summary')}
    assert len(allrows)==len(cfg['scales'])*len(cfg['budgets'])*len(cfg['methods'])*2
    for ident,row in allrows.items():
        avg=defaultdict(list)
        for seed in cfg['seeds']:
            bits=obs.pop((ident,seed))
            assert len(bits)==len(cfg['folds'])
            t=srows.pop((ident,seed))
            for name in bits[0]:
                q=mean(b[name] for b in bits)
                check(q,t[name])
                avg[name].append(q)
        for name,z in avg.items():
            check(mean(z),row[name])
            if len(z)>1:
                check(stdev(z),row[name+'_sd'])
            if name+'_wins' in row:
                check(sum(x>EPS for x in z),row[name+'_wins'])
                check(sum(x<-EPS for x in z),row[name+'_losses'])
        for name,num in counts[ident].items():
            check(num,row[name])
    assert not srows and not obs
    for field,delta in [('gb','vs_gb'),('gb_guard','vs_guard'),('joint','d')]:
        checkclass=Counter()
        for row in rows(out,'class_summary'):
            checkclass[key(row)]+=float(row['contribution_vs_'+field])
        assert set(checkclass)==set(allrows)
        for ident,v in checkclass.items():
            check(v,allrows[ident][delta])
    print('Independent verification passed:',len(data['folders']),'frozen inputs,',
          summary['done']['records'],'records,',len(allrows),'summary cells,',c1,'C1 models.')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('source',type=Path)
    ap.add_argument('out',type=Path)
    a=ap.parse_args()
    if not __debug__:
        ap.error('assertions required')
    verify(a.source,a.out)

