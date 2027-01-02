"""Paired G1 evaluation, rank diagnostics, and reaggregation of the frozen server export."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
from reproduction.sources import verified_source
import numpy as np
import pandas as pd
from reports.candidate_ablation_report import (aggregate, check_signal, metrics, reconstruct, sha, DDOS, HTTP,
                               KEY, CELL, METHOD, ROOT, EPS)

OLD = ('GB','KM','Tree')
NEW = ('G1','KM1','Tree1')
PRIMARY = ('GB','G1','GB_guard','G1_guard','joint')
C1 = ROOT/'runs/full3_20270101_165113_1990691/derived.json.gz'
ARCHIVE = ROOT/'verified/c1_20270101_165113'


def read(p):
    return json.loads(gzip.decompress(p.read_bytes()))


def digest(z):
    return hashlib.sha256(json.dumps(z,ensure_ascii=False).encode()).hexdigest()


def check(a,b):
    np.testing.assert_allclose(a,b,atol=1e-9,rtol=0,equal_nan=True)


def ranking(v):
    a=np.asarray(v,float)
    return (a[None,:]>a[:,None]+EPS).sum(axis=1)+1


def winners(v):
    a=np.asarray(v,float)
    return np.flatnonzero(a>=a.max()-EPS)


def validate(source,smoke):
    data=read(source)
    audit=read(source.parent/'g1_audit.json.gz')
    old=read(C1)
    cfg=data['config.json']
    assert cfg['smoke']==smoke and cfg['c1_export']==sha(C1)
    assert cfg['c1_lock']==digest(old['frozen.json']) and cfg['c1_config']==digest(old['config.json'])
    for name,h in cfg['sha256'].items():
        verified_source('g1', name, h)
    for attr,name in [('code','g1_audit'),('c1_audit','c1_audit'),('leaves','p2_leaves')]:
        assert audit[attr]==sha(ROOT/'scripts'/(name+'.py'))
    assert audit['frozen']==digest(data['frozen.json'])
    assert len(data['folders'])==(4 if smoke else 150)
    assert set(data['folders'])==set(audit['records'])==set(data['frozen.json'])
    assert set(data['folders'])=={f'{ds}/{s}_{f}/{p}' for ds in ('X','Edge')
                                   for s in cfg['seeds'] for f in cfg['folds'] for p in cfg['scales']}
    assert len(cfg['methods'])==21
    return data,old,audit


def choices(d,f,old,ident,names):
    fields=f['candidates']
    assert f['prefix']==old['prefix'] and fields==old['candidates']
    assert [a for a in names if a not in f['prefix']]==fields
    reconstruct(old,names,ident)
    methods=f['methods']
    assert set(methods)==set(d['config.json']['methods'])
    assert all(v==old['methods'][m] for m,v in methods.items() if m in old['methods'])
    scores={'joint':np.array(old['joint']),'CMIM':np.array(old['cmim'])}
    for family in OLD+NEW:
        r=old if family in OLD else f
        full=r['full'][family]
        parts=[r['inner'][side][family] for side in ('A','B')]
        status=r['diagnostic'][family]
        for i,_ in enumerate(fields):
            check_signal(status,parts,i)
            assert all(names[item['control'][i]] in f['prefix'] for item in parts)
        B=np.array(full['fit'])
        scores[family]=B
        guard=family+'_guard'
        scores[guard]=np.where(status['main'],.1*B,B)
        top=winners(B)[0]
        review=scores['joint'] if max(scores['joint'])>EPS else scores[guard]
        scores[family+'_review']=review if status['main'][top] else B
    for name,v in scores.items():
        result=methods[name]
        high=winners(v)
        assert fields[high[0]]==result['field'] and len(high)==result['ties']
        assert abs(float(v.max())-result['score'])<EPS
    return scores


def evaluated(t,ident,case,old,entry,info,labels):
    m=case['methods']
    k=str(ident['k'])
    names=entry['choices']['names']
    prefix=case['prefix']
    for method,pick in m.items():
        field=pick['field']
        tag=entry['links'][k][method]
        selected=prefix+([field] if field is not None else [])
        assert tag=='-'.join(map(str,sorted(entry['original'].index(a) for a in selected)))
        assert sorted(names.index(a) for a in selected)==entry['models'][tag]['cols']
        perf,cf,cr=info[tag]
        family=method.split('_')[0]
        ref=family if family in NEW+OLD else 'GB'
        r=case if ref in NEW else old
        top=m[ref]['field']
        status=r['diagnostic'][ref]
        fields=case['candidates']
        row=dict(**ident,method=method,field=field,tag=tag,prefix='|'.join(prefix),parent=ref,
                 groups=r['full'][ref]['groups'] if family in NEW+OLD else None,
                 match_gb=int(field==m['GB']['field']),match_g1=int(field==m['G1']['field']),
                 match_joint=int(field==m['joint']['field']),changed=int(field!=top),
                 trigger=int(status['main'][fields.index(top)]),transition=top,
                 http=int(field in HTTP and HTTP<=set(selected)),icmp_udp=int(field in DDOS),
                 tcp=int(field=='tcp.checksum'),port=int(field=='Des_port'),process=int(field=='Avg_num_Proc/s'),
                 **perf)
        if field is not None:
            prob=entry['held'][k][field]
            n=prob['n']
            assert n==sum(entry['counts'])
            er=prob['err']/n
            e0=prob['mode']/n
            i=fields.index(field)
            row.update(ties=pick['ties'],score=pick['score'],proxy=prob['ctrl'],
                       outer_err=er,outer_mode=e0,outer_support=prob['support']/n,
                       near=int(prob['support']/n>=.90 and e0>=.05 and er<=.03 and er<=.1*e0),
                       outer_joint=prob['gain'],joint_zero=int(prob['gain']<=EPS),
                       candidate_guard=int(status['main'][i]),error=status['e'][i],remaining=status['r'][i])
        t['folds'].append(row)
        for label,support,f1,recall in zip(labels,entry['counts'],cf,cr):
            t['classes'].append(dict(**ident,method=method,label=label,n=support,
                                     f1=f1,recall=100*recall,contribution=100*f1/len(cf)))


def cross_table(t,ident,f,old,pair,fields,sc,aliases):
    """Preserve each direction; fit and validation profiles are independent recounts."""
    for side in ('full','A','B'):
        tr=f['traces'][side]
        audit=pair[side]
        fit,val=audit['fit'],audit['valid']
        state=tr['states']
        assert len(state)==tr['old']==fit['old'] and tr['new']==fit['new']
        assert len(tr['parent'])==tr['new']
        old_methods=old['full'] if side=='full' else old['inner'][side]
        new_methods=f['full'] if side=='full' else f['inner'][side]
        assert tr['before']==old_methods['GB']['fingerprint']
        assert tr['after']==new_methods['G1']['fingerprint']
        st=dict(**ident,side=side,n=fit['n'],n_checked=val['n'],old=tr['old'],new=tr['new'])
        for tag,ref in [('old',old_methods),('new',new_methods)]:
            for family,z in ref.items():
                st[family+'_groups']=z['groups']
            st.update({tag+'_'+a:b for a,b in tr[tag+'_stops'].items()})
        if tr['old']==tr['new']:
            assert all(new_methods[n]['fingerprint']==old_methods[o]['fingerprint'] for o,n in zip(OLD,NEW))
        for name in ('indivisible','no_axis','no_valid','rejected','accepted'):
            st[name]=state.count(name)
        st['added']=tr['new']-tr['old']
        st['old_legal']=st['rejected']+st['accepted']
        st['extra_attempts']=sum(a['old_leaf'] is None for a in tr['events'])
        assert st['old_no_split']==sum(st[n] for n in ('indivisible','no_axis','no_valid','rejected','accepted'))
        for e in tr['events']:
            chosen_axis=e['chosen_axis']
            assert e['first_small']<32 and e['n']>=64 and e['depth']<10
            if chosen_axis is not None:
                assert e['new_small']>=32 and e['state'] in ('rejected','accepted')
            t['events'].append(dict(**ident,side=side,original=int(e['old_leaf'] is not None),
                                 axis=f['prefix'][chosen_axis] if chosen_axis is not None else None,**e))
        t['partitions'].append(st)
        if side=='full':
            for stage,block in [('fit',fit),('test',val)]:
                for region in block['regions']:
                    row={a:b for a,b in region.items() if '/' not in a}
                    row.update(lost=row['prior_h']-row['joint_h'],recovered=row['prior_h']-row['new_h'])
                    t['regions'].append(dict(**ident,stage=stage,**row))
                    for name in audit['support']:
                        a,b=region['old/'+name],region['new/'+name]
                        t['local'].append(dict(**ident,stage=stage,state=region['state'],field=name,
                                               before=a,after=b,delta=b-a))
                for col in ('prior_h','new_h','joint_h','lost_old','lost_new','recovered','accepted_mass'):
                    source = 'train' if stage=='fit' else 'test'
                    aliases[source+'_'+col]=block[col]
        for which,family,ref in [('0','GB',old_methods),('1','G1',new_methods)]:
            a,b=map(lambda q:np.array(q['B'+which]),(fit,val))
            check(a,ref[family]['fit'])
            if side!='full':
                check(b,ref[family]['checked'])
            ra,rb=ranking(a),ranking(b)
            i=int(winners(a)[0])
            j=fields.index(f['methods']['joint']['field'])
            rho=np.corrcoef(ra,rb)[0,1] if np.std(ra)*np.std(rb)>0 else np.nan
            t['cross'].append(dict(**ident,side=side,method=family,stage='outer' if side=='full' else 'inner',
                 n=fit['n'],n_valid=val['n'],fit_groups=fit['old' if which=='0' else 'new'],
                 groups=val['old' if which=='0' else 'new'],chosen=fields[i],fit_top=a[i],checked_top=b[i],
                 checked_rank=rb[i],retained=int(rb[i]==1),rank_corr=rho,mae=np.mean(np.abs(a-b)),
                 joint_rank=ra[j],joint_checked_rank=rb[j],lost=val['lost_old' if which=='0' else 'lost_new'],
                 recovered=val['recovered'],accepted_mass=val['accepted_mass']))
        for name,cov in audit['support'].items():
            i=fields.index(name)
            t['support'].append(dict(**ident,side=side,field=name,n=val['n'],
                old_low=cov['old']['low'],new_low=cov['new']['low'],old_zero=cov['old']['zero'],new_zero=cov['new']['zero'],
                old_fit=fit['B0'][i],new_fit=fit['B1'][i],old_valid=val['B0'][i],new_valid=val['B1'][i],
                **{'pick_'+method:int(f['methods'][method]['field']==name) for method in PRIMARY}))

def rank_table(t,ident,f,old,pair,sc,names):
    fields=f['candidates']
    picks={m:f['methods'][m]['field'] for m in PRIMARY}
    info=dict(**ident,prefix='|'.join(f['prefix']),**picks)
    both=pair['full']
    info['old_leaves']=both['fit']['old']
    info['new_leaves']=both['fit']['new']
    cross_table(t,ident,f,old,pair,fields,sc,info)
    vectors={m:sc[m] for m in PRIMARY}
    for side in ('A','B'):
        for key,which in [('GB','0'),('G1','1')]:
            vectors[side+'_'+key]=np.array(pair[side]['valid']['B'+which])
    for key,which in [('GB','0'),('G1','1')]:
        vectors['test_'+key]=np.array(both['valid']['B'+which])
        check(vectors[key],both['fit']['B'+which])
    ranks={m:ranking(v) for m,v in vectors.items()}
    for i,name in enumerate(fields):
        rec=dict(**ident,field=name)
        for m,v in vectors.items():
            rec[m]=v[i]
            rec[m+'_rank']=ranks[m][i]
        for family,src in [('GB',old),('G1',f)]:
            z=src['diagnostic'][family]
            for k in ['main','copy','res','base','restored','r','e','e0','coverage','supported']:
                rec[family+'_'+k]=z[k][i]
            for side in ('A','B'):
                rec[family+'_control_'+side]=names[src['inner'][side][family]['control'][i]]
        t['candidates'].append(rec)
    for anchor,look in {**{m:[n] for m,n in picks.items()},'target':list(DDOS),
                        'http':list(HTTP),'tcp':['tcp.checksum']}.items():
        ids=[i for i,n in enumerate(fields) if n in look]
        if not ids:
            continue
        for name in ('GB','G1','GB_guard','G1_guard','joint','test_GB','test_G1'):
            info[anchor+'_rank_'+name]=int(min(ranks[name][ids]))
            info[anchor+'_score_'+name]=float(max(vectors[name][ids]))
    t['ranks'].append(info)


def combined(data,prev,audit):
    cfg=data['config.json']
    t=defaultdict(list)
    nmodels=nmatch=0
    for base,ent in data['folders'].items():
        r=ent['choices']
        prior=prev['folders'][base]
        assert digest(r)==data['frozen.json'][base]
        assert digest(prior['choices'])==prev['frozen.json'][base]==r['c1_digest']
        ds=r['ds']
        assert base==f"{ds}/{r['seed']}_{r['fold']}/{r['p']}"
        assert all(r[k]==prior['choices'][k] for k in ('source_split','sampling','halves','q_sha256','n','n_a','names'))
        assert ent['rare']==prior['rare'] and ent['counts']==prior['counts']
        labels=cfg['data'][ds]['labels']
        meta={a:r[a] for a in KEY if a!='k'}
        t['samples'].append(dict(**meta,n=r['n'],n_a=r['n_a'],n_b=r['n']-r['n_a'],test=sum(ent['counts']),
                           models=len(ent['models']),rare='|'.join(labels[i] for i in ent['rare']),seconds=r['seconds'],
                           frozen=data['frozen.json'][base],prior=r['c1_digest']))
        results={}
        for tag,model in ent['models'].items():
            results[tag]=metrics(model['cm'],labels,ent['rare'],ent['counts'])
            assert abs(results[tag][0]['f1']-model['macro_f1'])<EPS
            nmodels+=1
            if tag in prior['models']:
                assert model['cols']==prior['models'][tag]['cols'] and model['cm']==prior['models'][tag]['cm']
                nmatch+=1
        for k,f in r['cases'].items():
            old=prior['choices']['cases'][k]
            ident=dict(meta,k=int(k))
            scores=choices(data,f,old,ident,r['names'])
            evaluated(t,ident,f,old,ent,results,labels)
            rank_table(t,ident,f,old,audit['records'][base][k],scores,r['names'])
    assert nmatch==data['done.json']['matched_c1'] and nmodels==data['done.json']['models']
    return {k:pd.DataFrame(rows) for k,rows in t.items()}


def add_deltas(t):
    f=t['folds']
    klass=t['classes']
    keyed=f.set_index(KEY+['method'],verify_integrity=True)
    index=f.set_index(KEY).index
    def ref(m,col):
        return keyed.xs(m,level='method')[col].reindex(index).to_numpy()
    base={'prefix':'u','joint':'d','GB':'vs_gb','GB_guard':'vs_guard','G1':'vs_g1',
          'GB_review':'vs_review','CMIM':'vs_cmim','KM':'vs_km','KM1':'vs_km1',
          'Tree':'vs_tree','Tree1':'vs_tree1'}
    for name,label in base.items():
        f[label]=100*(f.f1-ref(name,'f1'))
    for m in ['GB','GB_guard','G1','joint']:
        for name in ('pair','rare','far'):
            f[name+'_vs_'+m.lower()]=f[name]-ref(m,name)
    f['gb_field']=ref('GB','field')
    f['orig_group']=np.where(f.ds=='Edge',np.where(ref('GB','http')==1,'HTTP pair','other'),
                  np.where(f.gb_field.isin(['Des_port','Avg_num_Proc/s']),f.gb_field,'other'))
    for m in ('GB','GB_guard','joint'):
        z=klass[klass.method==m].set_index(KEY+['label']).reindex(klass.set_index(KEY+['label']).index)
        for col,factor in [('contribution',1),('f1',100),('recall',1)]:
            klass[col+'_vs_'+m.lower()]=factor*(klass[col]-z[col].to_numpy())
        check(klass.groupby(KEY+['method'])['contribution_vs_'+m.lower()].sum(),
                   f.set_index(KEY+['method'])[base[m]].sort_index())
    prior=pd.read_csv(ARCHIVE/'folds.csv')
    pair=f[f.method.isin(prior.method)].merge(prior,on=KEY+['method'],how='left',
                        validate='one_to_one',suffixes=('','_c1'))
    assert len(pair)==12*len(t['ranks'])
    for name in ('field','tag','prefix'):
        assert pair[name].fillna('').eq(pair[name+'_c1'].fillna('')).all()
    for col in ['f1','pair','rare','far','http','near','u','d','vs_gb','outer_joint']:
        check(pair[col],pair[col+'_c1'])
    return len(pair)


def directional(t,smoke):
    f=t['folds']
    cols=['f1','u','d','vs_gb','vs_guard','vs_g1','vs_review','vs_km','vs_tree','vs_km1','vs_tree1','vs_cmim',
          'rare','far','pair','pair_vs_gb','rare_vs_gb','far_vs_gb','rare_vs_joint','far_vs_joint',
          'rare_vs_gb_guard','far_vs_gb_guard','pair_vs_gb_guard','outer_err','outer_joint','groups']
    cols0=['http','tcp','icmp_udp','port','process','match_gb','match_g1','match_joint','near',
           'joint_zero','trigger','candidate_guard','changed']
    seed,res=aggregate(f,METHOD,cols)
    totals=f.groupby(METHOD)[cols0].sum(min_count=1).add_suffix('_n')
    totals['n']=f.groupby(METHOD).size()
    for name,v in (('ties',f.ties>1),('zero',f.score<=EPS)):
        totals[name+'_n']=f.assign(sign=v).groupby(METHOD).sign.sum()
    for k in ('vs_gb','d','u','vs_guard','vs_g1','vs_review','vs_km1','vs_tree1','vs_cmim'):
        totals[k+'_wins']=seed.assign(win=seed[k]>EPS).groupby(METHOD).win.sum()
        totals[k+'_losses']=seed.assign(loss=seed[k]<-EPS).groupby(METHOD).loss.sum()
    res=res.merge(totals.reset_index(),on=METHOD,validate='one_to_one')
    res['pass_edge']=None
    if not smoke:
        for p in [1,3]:
            mask=(res.ds=='Edge')&(res.k==8)&(res.p==p)
            ref=res[mask&(res.method=='GB')].iloc[0]
            v=res[mask & res.method.isin(['G1','G1_guard','G1_review'])]
            res.loc[v.index,'pass_edge']=((v.http_n<ref.http_n)&(v.pair_vs_gb<-EPS)&
                                          (v.vs_gb>EPS)&(v.vs_gb_wins>=4))
    t['seeds'],t['summary']=seed,res
    cc=['f1','recall','contribution']+[a+'_vs_'+b for b in ('gb','gb_guard','joint')
                                              for a in ('f1','recall','contribution')]
    t['class_seeds'],t['class_summary']=aggregate(t['classes'],METHOD+['label'],cc)
    t['strata']=f.groupby(METHOD+['orig_group']).agg(n=('fold','size'),f1=('f1','mean'),
                 u=('u','mean'),d=('d','mean'),vs_gb=('vs_gb','mean'),match=('match_gb','sum'),
                 rare_vs_gb=('rare_vs_gb','mean'),far_vs_gb=('far_vs_gb','mean')).reset_index()
    t['transitions']=f[f.method.isin(['G1','G1_guard','G1_review'])].groupby(
        METHOD+['gb_field','field']).agg(n=('fold','size'),vs_gb=('vs_gb','mean'),d=('d','mean'),
          u=('u','mean'),pair_vs_gb=('pair_vs_gb','mean')).reset_index()
    keys=['method','f1','u','d','vs_gb','vs_guard','pair','rare','far','http','icmp_udp','tcp','near']
    frame=f[f.method.isin(PRIMARY+('GB_review','G1_review'))].set_index(KEY+['method'])[keys[1:]].unstack()
    frame.columns=[m+'_'+col for col,m in frame.columns]
    a=t['ranks'].merge(frame.reset_index(),on=KEY,validate='one_to_one')
    a['interaction']=a.G1_guard_vs_guard-a.G1_vs_gb
    a['added']=a.new_leaves-a.old_leaves
    a['switch']=(a.GB!=a.G1).astype(int)
    a['switch_guard']=(a.GB_guard!=a.G1_guard).astype(int)
    a['loss_drop']=a.test_lost_old-a.test_lost_new
    for name in ('target','joint','http','tcp'):
        for suffix in ('','_guard'):
            old=name+'_rank_GB'+suffix
            new=name+'_rank_G1'+suffix
            if old in a:
                a[name+'_movement'+suffix]=a[old]-a[new]
    t['ranks']=a
    cols=['G1_vs_gb','G1_guard_vs_guard','G1_guard_vs_gb','GB_guard_vs_gb','G1_review_vs_gb','interaction',
          'G1_d','G1_u','G1_f1','GB_f1','test_lost_old','test_lost_new','loss_drop','test_accepted_mass',
          'old_leaves','new_leaves','added']
    t['effect_seeds'],t['effects']=aggregate(a,CELL,cols)
    t['switches']=a.groupby(CELL+['switch']).agg(n=('fold','size'),added=('added','mean'),
          vs_gb=('G1_vs_gb','mean'),d=('G1_d','mean'),u=('G1_u','mean'),recovered=('loss_drop','mean'),
          accepted=('test_accepted_mass','mean')).reset_index()

def diagnostic_summaries(t):
    a=t['ranks']
    b=t['partitions'].query("side=='full'")
    t['groups']=b.groupby(CELL).agg(
        folds=('fold','size'),old=('old','sum'),new=('new','sum'),added=('added','sum'),
        old_median=('old','median'),new_median=('new','median'),km_median=('KM_groups','median'),
        km1_median=('KM1_groups','median'),tree_median=('Tree_groups','median'),tree1_median=('Tree1_groups','median'),
        size=('old_size','sum'),depth=('old_depth','sum'),bic=('old_bic','sum'),no_split=('old_no_split','sum'),
        indivisible=('indivisible','sum'),no_axis=('no_axis','sum'),no_valid=('no_valid','sum'),
        legal=('old_legal','sum'),rejected=('rejected','sum'),accepted=('accepted','sum'),
        extra_attempts=('extra_attempts','sum')).reset_index()
    regions=t['regions']
    joint=regions.groupby(KEY+['stage']).agg(mass=('mass','sum'),gain=('recovered','sum')).reset_index()
    check(joint.mass,1)
    assert (regions[regions.state!='accepted'].recovered.abs()<1e-8).all()
    grp=regions.groupby(CELL+['stage','state']).sum(numeric_only=True).drop(columns=['seed','fold'])
    den=regions.drop_duplicates(KEY+['stage']).groupby(CELL+['stage']).size()
    for col in ['mass','prior_h','new_h','joint_h','lost','recovered']:
        grp[col]=grp[col]/den
    grp['loss_share']=grp.lost/grp.groupby(level=CELL+['stage']).lost.transform('sum')
    denom=grp.groupby(level=CELL+['stage']).pair_total.transform('sum')
    for col in ('mixed_new','mixed_old','pair_total'):
        grp[col+'_share']=grp[col]/denom
    t['region_summary']=grp.reset_index()
    local=t['local'].groupby(KEY+['stage','field'])[['before','after']].sum().reset_index()
    cc=t['candidates'].set_index(KEY+['field'])
    for stage,pre in [('fit',''),('test','test_')]:
        data=local[local.stage==stage].set_index(KEY+['field'])
        z=cc.reindex(data.index)
        check(data.before,z[pre+'GB'])
        check(data.after,z[pre+'G1'])
    c=t['cross']
    t['cross_summary']=c.groupby(METHOD+['stage']).agg(n=('seed','size'),fit_top=('fit_top','mean'),
        checked_top=('checked_top','mean'),retained=('retained','sum'),checked_rank=('checked_rank','median'),
        rank_corr=('rank_corr','mean'),mae=('mae','mean'),joint_fit=('joint_rank','median'),
        joint_checked=('joint_checked_rank','median'),lost=('lost','mean'),
        recovered=('recovered','mean'),accepted_mass=('accepted_mass','mean')).reset_index()
    support=t['support']
    rows=[]
    for name in PRIMARY:
        z=support[support['pick_'+name]==1].copy()
        assert len(z)==len(a)*3
        z['picked']=name
        z['stage']=np.where(z.side=='full','test','inner')
        rows.append(z)
    support=pd.concat(rows,ignore_index=True)
    t['support_summary']=support.groupby(CELL+['picked','stage'])[
        ['old_low','new_low','old_zero','new_zero','old_fit','new_fit','old_valid','new_valid']].mean().reset_index()
    summary=[]
    for ident,v in a.groupby(CELL):
        r=dict(zip(CELL,ident))
        for col in ('switch','switch_guard'):
            r[col]=int(v[col].sum())
        for name in ('target','joint','http','tcp'):
            for suffix in ('','_guard'):
                if name+'_movement'+suffix not in v:
                    continue
                z=v[name+'_movement'+suffix].dropna()
                if not len(z):
                    continue
                key=name+suffix+'_'
                r.update({key+'n':len(z),key+'up':int((z>0).sum()),key+'down':int((z<0).sum()),
                          key+'old':v[name+'_rank_GB'+suffix].median(),
                          key+'new':v[name+'_rank_G1'+suffix].median()})
        summary.append(r)
    t['rank_summary']=pd.DataFrame(summary)


def build(source,out,smoke):
    raw,old,audit=validate(source,smoke)
    t=combined(raw,old,audit)
    n=add_deltas(t)
    directional(t,smoke)
    diagnostic_summaries(t)
    done=raw['done.json']
    assert len(t['folds'])==done['records'] and len(t['ranks'])==done['prefixes']
    assert int(t['groups'].old.sum())==audit['summary']['old_leaves']
    assert int(t['groups'].new.sum())==audit['summary']['new_leaves']
    assert len(t['summary'])==(168 if smoke else 420)
    out.mkdir(parents=True,exist_ok=True)
    for name,df in t.items():
        df.to_csv(out/(name+'.csv'),index=False)
    checks=dict(run=source.parent.name,source_sha256=sha(source),audit_sha256=sha(source.parent/'g1_audit.json.gz'),
                report_sha256=sha(Path(__file__)),done=done,audit=audit['summary'],config=raw['config.json'],
                c1_matched_rows=n,rows={k:len(v) for k,v in t.items()})
    (out/'checks.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf8')
    print('C1 comparisons',n,'G1',checks['rows'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('source',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--smoke',action='store_true')
    a=parser.parse_args()
    if not __debug__:
        parser.error('assertions required')
    build(a.source,a.out,a.smoke)

