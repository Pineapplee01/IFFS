"""Derive and independently check C1 attribution and paired results from the exported files."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from reproduction.sources import verified_source

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
P1=ROOT/'verified/p1_20270101_002949'
P2=ROOT/'verified/p2_20270101_015029'
KEY=['ds','seed','fold','p','k']
CELL=['ds','p','k']
METHOD=CELL+['method']
FAMILIES=('GB','KM','Tree')
HTTP={'http.request.method','http.request.version'}
DDOS={'icmp.checksum','udp.stream'}
BASE=['prefix','CMIM','joint','GB','GB_min','KM','Tree']
EPS=1e-10


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_signal(d,parts,i):
    """Recompute all gates from held counts, independent of selection helpers."""
    n=sum(x['n'] for x in parts)
    err=sum(x['err'][i] for x in parts)/n
    mode=sum(x['base_err'][i] for x in parts)/n
    support=min(x['support'][i]/x['n'] for x in parts)
    available=all(x['valid'][i] for x in parts)
    ok=available and support>=.9 and min(x['n'] for x in parts)>=64
    b=sum(x['checked'][i]*x['n'] for x in parts)/n
    a=sum(x['after'][i]*x['n'] for x in parts)/n
    r=a/b if b>EPS else 1.
    rel=err/mode if mode>EPS else 1.
    def signals(e,t,h):
        return ok and mode>=.05 and err<=e and rel<=t, ok and b>EPS and r<=h
    c,v=signals(.03,.1,.1)
    calc=dict(e=err,e0=mode,coverage=support,available=available,supported=ok,base=b,restored=a,
              e_ratio=rel,r=r,copy=c,res=v,main=c and v,strict=all(signals(.01,.05,.05)),
              loose=all(signals(.05,.20,.20)))
    if d is not None:
        for k,x in calc.items():
            assert abs(d[k][i]-x)<1e-9,(k,d[k][i],x)
    return calc


def reconstruct(case,names,key):
    fields=case['candidates']
    assert [f for f in names if f not in case['prefix']]==fields
    assert len(case['prefix'])==key['k']-1
    values={'joint':case['joint'],'CMIM':case['cmim'],'GB_min':case['full']['GB']['minimum']}
    records=[]
    for family in FAMILIES:
        full=case['full'][family]
        parts=[case['inner'][t][family] for t in ('A','B')]
        d=case['diagnostic'][family]
        B=full['fit']
        values[family]=B
        top=fields.index(case['methods'][family]['field'])
        for i,f in enumerate(fields):
            z=check_signal(d,parts,i)
            inside=check_signal(None,[full],i)['main']
            assert inside==d['in_sample'][i]
            ctl=[names[x['control'][i]] for x in parts]
            assert set(ctl).issubset(case['prefix'])
            row=dict(**key,family=family,field=f,base_pick=int(i==top),groups=full['groups'],
                     raw=B[i],min_gain=full['minimum'][i],joint=case['joint'][i],cmim=case['cmim'][i],
                     ctl=names[full['control'][i]],ctl_a=ctl[0],ctl_b=ctl[1],
                     in_sample=inside,**z)
            for side,x in zip(('a','b'),parts):
                for col in ('n','n_fit','groups'):
                    row[side+'_'+col]=x[col]
                for col in ('checked','after','err','base_err','support','valid'):
                    row[side+'_'+col]=x[col][i]
            records.append(row)
        def adjusted(flag,weight=.1):
            return [v*(weight if m else 1) for v,m in zip(B,d[flag])]
        values[family+'_guard']=adjusted('main')
        recover=values['joint'] if max(values['joint'])>EPS else values[family+'_guard']
        values[family+'_review']=recover if d['main'][top] else B
        if family=='GB':
            for m in ['copy','res','strict','loose']:
                values['GB_'+m]=adjusted(m)
            values['GB_in']=adjusted('in_sample')
            values['GB_zero']=adjusted('main',0)
            values['GB_weak']=adjusted('main',.3)
    assert set(values)==set(case['methods'])-{'prefix'}
    for name,v in values.items():
        best=max(v)
        ties=[j for j,z in enumerate(v) if z>=best-EPS]
        m=case['methods'][name]
        assert fields[ties[0]]==m['field'] and len(ties)==m['ties'] and abs(m['score']-best)<1e-9
    return records


def metrics(cm,labels,rare,counts):
    """Rates in percentage points, macro F1 also in [0,1]."""
    cm=np.asarray(cm,dtype=int)
    n=cm.sum(1)
    assert n.tolist()==counts and len(labels)==len(counts)
    tp=cm.diagonal()
    recall=np.divide(tp,n,out=np.full(len(n),np.nan),where=n>0)
    f1=2*tp/np.maximum(n+cm.sum(0),1)
    pair=np.nan
    if 'DDoS_ICMP' in labels:
        i=labels.index('DDoS_ICMP')
        j=labels.index('DDoS_UDP')
        pair=100*(cm[i,j]+cm[j,i])/(n[i]+n[j])
    return dict(f1=f1.mean(),rare=100*np.nanmean(recall[rare]),
                far=100*(1-recall[0]),pair=pair),f1,recall


def paired_choice(record,case,entry,key,labels,metrics_by_tag):
    rows=[]; per_class=[]
    names=record['names']
    k=str(key['k'])
    candidates=case['candidates']
    fit=case['methods']
    for method,pick in fit.items():
        field=pick['field']
        tag=entry['links'][k][method]
        pred=entry['models'][tag]
        cols=sorted([names.index(f) for f in case['prefix']+([field] if field else [])])
        assert cols==pred['cols'] and len(cols)==len(set(cols))
        assert tag=='-'.join(map(str,sorted(entry['original'].index(names[i]) for i in cols)))
        values,cf,cr=metrics_by_tag[tag]
        assert abs(pred['macro_f1']-values['f1'])<1e-10
        parent=method.split('_')[0]
        if parent not in FAMILIES:
            parent='GB'
        proxy=fit[parent]['field']
        status=case['diagnostic'][parent]
        w=candidates.index(proxy)
        row=dict(**key,method=method,tag=tag,field=field,prefix='|'.join(case['prefix']),
                 parent=parent,base_field=proxy,parent_trigger=int(status['main'][w]),
                 changed=int(field!=proxy),match_gb=int(field==fit['GB']['field']),
                 match_joint=int(field==fit['joint']['field']),p1_model=int(pred['prior']),
                 http=int(field in HTTP and HTTP<=set(case['prefix']+[field])),
                 icmp_udp=int(field in DDOS),port=int(field=='Des_port'),process=int(field=='Avg_num_Proc/s'),
                 groups=case['full'][parent]['groups'],**values)
        if field is not None:
            o=entry['held'][k][field]
            n=o['n']
            assert n==sum(entry['counts'])
            e=o['err']/n
            e0=o['mode']/n
            near=o['support']/n>=.90 and e0>=.05 and e<=.03 and e<=.1*e0
            ix=candidates.index(field)
            row.update(ties=pick['ties'],score=pick['score'],proxy=o['ctrl'],outer_err=e,outer_mode=e0,
                       outer_support=o['support']/n,near=int(near),joint_zero=int(o['gain']<=EPS),
                       outer_joint=o['gain'],candidate_guard=int(status['main'][ix]),
                       copy=int(status['copy'][ix]),res=int(status['res'][ix]),error=status['e'][ix],
                       baseline_error=status['e0'][ix],remaining=status['r'][ix],
                       control_a=names[case['inner']['A'][parent]['control'][ix]],
                       control_b=names[case['inner']['B'][parent]['control'][ix]])
        rows.append(row)
        for label,support,f,r in zip(labels,entry['counts'],cf,cr):
            per_class.append(dict(**key,method=method,label=label,n=support,
                                  f1=f,recall=100*r,contribution=100*f/len(cf)))
    return rows,per_class


def rows(data):
    cfg=data['config.json']
    assert cfg['methods'][:7]==BASE and len(cfg['methods'])==20
    for f, h in cfg['sha256'].items():
        verified_source('c1', f, h)
    p1= pd.read_csv(P1/'samples.csv').set_index(['ds','seed','fold','p'])
    p2= pd.read_csv(P2/'samples.csv').query("side=='A'").set_index(['ds','seed','fold','p'])
    folds=[];classes=[];cand=[];samples=[];parts=[]
    models=matched=0
    for base,entry in data['folders'].items():
        rec=entry['choices']
        ds,s,f,p=[rec[k] for k in ('ds','seed','fold','p')]
        assert base==f'{ds}/{s}_{f}/{p}' and base in data['frozen.json']
        assert rec['n_a']>0 and rec['n']>rec['n_a']
        h=p1.loc[(ds,s,f,p)]
        assert rec['n']==h.n and rec['sampling']==h.indices_sha256 and rec['source_split']==h.split_sha256
        t=p2.loc[(ds,s,f,100)]
        assert t.split_digest==rec['halves']
        if p in [1,3,100]:
            t=p2.loc[(ds,s,f,p)]
            assert rec['n_a']==t.n_fit and rec['n']-rec['n_a']==t.n_valid
        assert set(entry['models'])=={tag for z in entry['links'].values() for tag in z.values()}
        labels=cfg['data'][ds]['labels']
        scores={tag:metrics(z['cm'],labels,entry['rare'],entry['counts']) for tag,z in entry['models'].items()}
        models+=len(scores)
        matched+=sum(int(z['prior']) for z in entry['models'].values())
        samples.append(dict(ds=ds,seed=s,fold=f,p=p,n=rec['n'],n_a=rec['n_a'],n_b=rec['n']-rec['n_a'],
                        test=sum(entry['counts']),rare='|'.join(labels[i] for i in entry['rare']),
                        models=len(scores),q_digest=rec['q_sha256'],half_digest=rec['halves'],
                        choices_digest=data['frozen.json'][base],seconds=rec['seconds']))
        for k,c in rec['cases'].items():
            key=dict(ds=ds,seed=s,fold=f,p=p,k=int(k))
            assert c['prefix']==h.cmim_order.split('|')[:int(k)-1]
            for family,full in c['full'].items():
                parts.append(dict(**key,family=family,groups=full['groups'],membership=full['fingerprint'],
                                  n=full['n'],inner_a=c['inner']['A'][family]['groups'],
                                  inner_b=c['inner']['B'][family]['groups'],
                                  **(c['stops'] if family=='GB' else {})))
            cand.extend(reconstruct(c,rec['names'],key))
            fr,cl=paired_choice(rec,c,entry,key,labels,scores)
            folds.extend(fr);classes.extend(cl)
    done=data['done.json']
    assert models==done['models'] and matched==done['matched_p1']
    assert len(folds)==done['records'] and len(samples)==done['fits']
    assert len(parts)==done['prefixes']*3
    return dict(folds=pd.DataFrame(folds),candidates=pd.DataFrame(cand),classes=pd.DataFrame(classes),
                samples=pd.DataFrame(samples),partitions=pd.DataFrame(parts))

def verify_reference(folds):
    prior=pd.read_csv(P1/'folds.csv').query("branch=='refit' and rf=='scaled' and k in [5,8]")
    current=folds[folds.method.isin(BASE)]
    pairs=current.merge(prior,on=KEY+['method'],how='left',validate='one_to_one',suffixes=('','_prior'))
    assert len(pairs)==len(current)
    for name in ('tag','prefix','field'):
        assert pairs[name].fillna('').eq(pairs[name+'_prior'].fillna('')).all(),name
    assert pairs.p1_model.eq(1).all()
    for name,ref,k in [('f1','macro_f1',1),('rare','rare_prior',100),('far','far_prior',100)]:
        np.testing.assert_allclose(pairs[name],pairs[ref]*k,atol=2e-10,rtol=0,equal_nan=True)
    return len(pairs)


def paired(folds,classes):
    keys=KEY+['method']
    assert not folds.duplicated(keys).any()
    refs=folds.set_index(keys)
    ix=folds.set_index(KEY).index
    def ref(method,column):
        if method=='parent':
            return refs[column].reindex(pd.MultiIndex.from_frame(folds[KEY+['parent']])).to_numpy()
        return refs.xs(method,level='method')[column].reindex(ix).to_numpy()
    for refname,out in [('prefix','u'),('GB','vs_gb'),('joint','d'),('parent','vs_parent'),
                        ('KM','vs_km'),('Tree','vs_tree'),('CMIM','vs_cmim'),
                        ('GB_guard','vs_guard'),('GB_copy','vs_copy'),('GB_min','vs_min')]:
        folds[out]=100*(folds.f1-ref(refname,'f1'))
    for col in ['pair','far','rare']:
        for anchor in ['GB','parent','joint']:
            folds[col+'_vs_'+anchor.lower()]=folds[col]-ref(anchor,col)
    for anchor in ('GB','joint'):
        folds['field_'+anchor.lower()]=ref(anchor,'field')
    folds['base_type']=np.where(folds.ds=='Edge',
        np.where(ref('GB','http')==1,'HTTP pair','other'),
        np.where(folds.field_gb=='Des_port','Des_port',np.where(folds.field_gb=='Avg_num_Proc/s','Avg_num_Proc/s','other')))
    c=classes.set_index(keys+['label'])
    for anchor in ['GB','joint']:
        z=c.xs(anchor,level='method')
        aligned=z.reindex(classes.set_index(KEY+['label']).index)
        for name,factor in [('contribution',1),('recall',1),('f1',100)]:
            classes[name+'_vs_'+anchor.lower()]=factor*(classes[name]-aligned[name].to_numpy())
        col='d' if anchor=='joint' else 'vs_gb'
        np.testing.assert_allclose(classes.groupby(keys)['contribution_vs_'+anchor.lower()].sum(),
            folds.set_index(keys)[col].sort_index(),atol=1e-9,rtol=0)
    # Confirm the additive reward identity before any averaging.
    np.testing.assert_allclose(folds.u,folds.d+100*(ref('joint','f1')-ref('prefix','f1')),atol=1e-9)


def aggregate(rows,keys,cols):
    seed=rows.groupby(keys+['seed'])[cols].mean()
    grp=seed.groupby(level=keys)
    result=grp.mean().join(grp.std().add_suffix('_sd'))
    result['seeds']=grp.size()
    return seed.reset_index(),result.reset_index()


def summarize(tables):
    f=tables['folds']; c=tables['classes']
    matched=verify_reference(f)
    paired(f,c)
    cols=['f1','u','d','vs_gb','vs_parent','vs_km','vs_tree','vs_cmim','vs_guard','vs_copy','vs_min',
          'rare','far','pair','pair_vs_gb','rare_vs_gb','far_vs_gb','pair_vs_joint','rare_vs_joint',
          'far_vs_joint','pair_vs_parent','rare_vs_parent','far_vs_parent','outer_err','outer_mode',
          'outer_joint','error','baseline_error','remaining']
    seed,summary=aggregate(f,METHOD,cols)
    counts=['http','icmp_udp','port','process','match_gb','match_joint','changed','near','joint_zero',
            'parent_trigger','candidate_guard','copy','res']
    grp=f.groupby(METHOD)
    a=grp[counts].sum(min_count=1).add_suffix('_n')
    a['n']=grp.size()
    a['ties_n']=f.assign(tied=f.ties.gt(1)).groupby(METHOD).tied.sum()
    a['zero_n']=f.assign(zero=f.score.le(EPS)).groupby(METHOD).zero.sum()
    summary=summary.merge(a.reset_index(),on=METHOD,validate='one_to_one')
    for col in ['d','u','vs_gb','vs_parent','vs_guard','vs_copy','vs_min','vs_km','vs_tree']:
        m=seed.groupby(METHOD)[col]
        signs=m.agg(**{col+'_wins':lambda v:(v>EPS).sum(),col+'_losses':lambda v:(v<-EPS).sum()}).reset_index()
        summary=summary.merge(signs,on=METHOD,validate='one_to_one')
    summary['edge_improved']=False
    for p in (1,3,10,30,100):
        mask=(summary.ds=='Edge') & (summary.p==p) & (summary.k==8)
        ref=summary[mask & (summary.method=='GB')]
        if len(ref):
            summary.loc[mask,'edge_improved']=(summary.loc[mask,'http_n'].lt(ref.http_n.iat[0])
                & summary.loc[mask,'pair_vs_gb'].lt(-EPS) & summary.loc[mask,'vs_gb'].gt(EPS)
                & summary.loc[mask,'vs_gb_wins'].ge(4))
    tables.update(seeds=seed,summary=summary)
    cols=['f1','recall','contribution','f1_vs_gb','contribution_vs_gb','recall_vs_gb',
          'f1_vs_joint','contribution_vs_joint','recall_vs_joint']
    cs,cc=aggregate(c,METHOD+['label'],cols)
    tables.update(class_summary=cc,class_seeds=cs)
    types=f.groupby(METHOD+['base_type']).agg(n=('fold','size'),u=('u','mean'),
        vs_gb=('vs_gb','mean'),d=('d','mean'),match_gb=('match_gb','sum'),pair=('pair','mean'),
        near=('near','sum'),pair_vs_gb=('pair_vs_gb','mean')).reset_index()
    types['effect_pp']=types.vs_gb*types.n/types.groupby(METHOD).n.transform('sum')
    np.testing.assert_allclose(types.groupby(METHOD).effect_pp.sum(),
                               summary.set_index(METHOD).vs_gb.sort_index(),atol=1e-9)
    tables['strata']=types
    nonprefix=f[f.method!='prefix']
    tables['transitions']=nonprefix.groupby(METHOD+['base_field','field']).agg(
        n=('seed','size'),vs_parent=('vs_parent','mean'),u=('u','mean'),d=('d','mean'),
        pair=('pair','mean'),near=('near','sum'),joint_zero=('joint_zero','sum')).reset_index()
    candidates=tables['candidates']
    pick=candidates.query("base_pick==1").copy()
    pick['type']=np.where(pick.field.isin(HTTP),'HTTP pair',np.where(
        pick.field.isin(['Avg_num_Proc/s','Des_port']),pick.field,'other'))
    tables['signals']=pick.groupby(CELL+['family','type']).agg(n=('field','size'),
        e=('e','mean'),e0=('e0','mean'),b=('base','mean'),after=('restored','mean'),
        coverage=('coverage','mean'),support=('supported','sum'),copy=('copy','sum'),
        res=('res','sum'),both=('main','sum'),in_sample=('in_sample','sum'),
        strict=('strict','sum'),loose=('loose','sum')).reset_index()
    return matched


def build(src,out,smoke):
    data=json.loads(gzip.decompress(src.read_bytes()))
    cfg=data['config.json']
    assert cfg['smoke']==smoke
    tables=rows(data)
    matched=summarize(tables)
    assert len(tables['summary'])==2*len(cfg['scales'])*2*20
    if not smoke:
        assert tables['summary'].n.eq(15).all() and tables['summary'].seeds.eq(5).all()
        assert len(tables['folds'])==6000 and matched==2100
    out.mkdir(parents=True,exist_ok=True)
    for name,df in tables.items():
        df.to_csv(out/(name+'.csv'),index=False)
    checks=dict(run=src.parent.name,source_sha256=sha(src),analysis_sha256=sha(Path(__file__)),
                config=cfg,done=data['done.json'],p1_matched_rows=matched,
                rows={k:len(v) for k,v in tables.items()})
    (out/'checks.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf8')
    print('verified P1 rows',matched,'output',checks['rows'],flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('snapshot',type=Path)
    ap.add_argument('out',type=Path)
    ap.add_argument('--smoke',action='store_true')
    a=ap.parse_args()
    build(a.snapshot,a.out,a.smoke)

