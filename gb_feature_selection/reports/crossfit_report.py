"""Summarize audited cross-fitting records. No raw sample arrays are required."""
import argparse
import gzip
import hashlib
import itertools
import json
from pathlib import Path
from reproduction.sources import verified_source

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
P1=ROOT/'verified'/'p1_20270101_002949'
KEY=['ds','seed','fold','p','side']
CONDITION=['ds','k','p']
METHODS=('joint','GB','KM','Tree')
STAGES=('fit','frozen','rebuilt')
PAIRS={'fixed':('fit','frozen'),'independent':('fit','rebuilt'),'partition':('frozen','rebuilt')}
EPS=1e-10


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ranks(values):
    """Descending midranks. Within EPS of a block's highest value is a tie."""
    v=np.asarray(values,float)
    assert len(v) and np.isfinite(v).all() and v.min()>=-EPS
    order=np.argsort(-v,kind='stable')
    out=np.empty(len(v),float)
    start=0
    while start<len(v):
        end=start+1
        while end<len(v) and v[order[end]]>=v[order[start]]-EPS:
            end+=1
        out[order[start:end]]=(start+1+end)/2
        start=end
    winners=np.flatnonzero(v>=v.max()-EPS)
    assert np.array_equal(winners,np.flatnonzero(out==out.min()))
    return out,winners


def compare(a,b):
    """Errors compare all candidates. A constant vector makes rho undefined."""
    a,b=np.asarray(a,float),np.asarray(b,float)
    x,ta=ranks(a)
    y,tb=ranks(b)
    assert len(x)==len(y)
    unique=len(ta)==len(tb)==1
    const_a=len(ta)==len(x)
    const_b=len(tb)==len(y)
    valid=not (const_a or const_b)
    rho=np.corrcoef(x,y)[0,1] if valid else np.nan
    hit=int(ta[0]==tb[0])
    inter=len(np.intersect1d(ta,tb))
    return dict(mae=float(np.mean(np.abs(a-b))),rho=rho,rho_valid=int(valid),
                first=hit,unique=int(unique),unique_hit=hit if unique else np.nan,
                informative_hit=hit if valid else np.nan,overlap=int(inter>0),
                random_hit=inter/(len(ta)*len(tb)),left_tied=int(len(ta)>1),
                right_tied=int(len(tb)>1),left_const=int(const_a),right_const=int(const_b),
                left_zero=int(a.max()<=EPS),right_zero=int(b.max()<=EPS),
                left_choice_gap=float(b.max()-b[ta[0]]),choice_change=float(b[ta[0]]-a[ta[0]]),
                choice_abs_change=float(abs(b[ta[0]]-a[ta[0]])),choice_next_rank=float(y[ta[0]]))


def aggregate(df,cols,metrics):
    """Means over valid directions within folds, folds within seeds, seeds within cells."""
    fold_mean=df.groupby(cols+['seed','fold'])[metrics].mean()
    seed=fold_mean.groupby(level=cols+['seed']).mean().reset_index()
    grp=seed.groupby(cols)[metrics]
    summary=grp.mean().join(grp.std().add_suffix('_sd'))
    summary['seeds']=grp.size()
    return seed,summary.reset_index()


def class_metrics(cm):
    cm=np.asarray(cm,dtype=np.int64)
    assert cm.ndim==2 and cm.shape[0]==cm.shape[1] and (cm>=0).all()
    true=cm.sum(1)
    predicted=cm.sum(0)
    f1=2*cm.diagonal()/np.maximum(1,true+predicted)
    recall=np.divide(cm.diagonal(),true,out=np.full(len(cm),np.nan),where=true!=0)
    return f1,recall


def rf_rows(r,labels,support,case,key):
    rows,by_class=[],[]
    links=r['rf']['links']
    models=r['rf']['models']
    assert set(links.values())==set(models)
    baseline=case['prefix']
    for mode in ('raw','binned'):
        all_scores={}
        for name in ['prefix',*METHODS]:
            rec=models[links[name+'_'+mode]]
            field='' if name=='prefix' else case['methods'][name]['selected']
            expected=baseline+([field] if field else [])
            assert sorted(expected)==sorted(rec['columns'])
            assert rec['columns']==sorted(expected,key=r['names'].index)
            cm=np.array(rec['cm'],dtype=np.int64)
            assert np.array_equal(cm.sum(1),support)
            f1,recall=class_metrics(cm)
            all_scores[name]=(f1,recall,cm,field)
        base=all_scores['prefix'][0]
        joint=all_scores['joint'][0]
        for name,(f1,recall,cm,field) in all_scores.items():
            v=dict(**key,k=8,mode=mode,method=name,field=field,
                   tag=links[name+'_'+mode],macro_f1=f1.mean(),
                   present_f1=f1[np.array(support)>0].mean(),
                   u=100*(f1-base).mean(),d=100*(f1-joint).mean(),
                   relative_pct=100*(f1-joint).mean()/joint.mean() if joint.mean()>0 else np.nan,
                   vs_km=100*(f1-all_scores['KM'][0]).mean(),
                   vs_tree=100*(f1-all_scores['Tree'][0]).mean(),
                   far=1-recall[0])
            rows.append(v)
            for j,label in enumerate(labels):
                by_class.append(dict(**key,k=8,mode=mode,method=name,field=field,label=label,
                      support=support[j],predicted=cm[:,j].sum(),correct=cm[j,j],f1=f1[j],
                      recall=recall[j],delta_pp=100*(f1[j]-joint[j]),
                      contribution=100*(f1[j]-joint[j])/len(labels)))
    return rows,by_class


def case_records(rec,key,fit_n,val_n,writer):
    case=rec['methods']
    assert set(case)==set(METHODS)
    fields=rec['candidates']
    prefix=rec['prefix']
    assert len(prefix)+1==key['k']
    assert not (set(prefix)&set(fields)) and len(set(fields))==len(fields)
    winners={m:fields.index(case[m]['selected']) for m in METHODS}
    stats={}
    for m in METHODS:
        row=case[m]
        assert -1-EPS <= row['ari'] <= 1+EPS
        for stage in STAGES:
            info=row[stage]
            prof=info['profile']
            assert prof['n']==(fit_n if stage=='fit' else val_n)
            assert prof['varying_n']<=prof['mixed_n']<=prof['n']
            vals=np.array(info['gains'])
            assert len(vals)==len(fields) and vals.max()<=prof['h_y']+EPS
            rk,best=ranks(vals)
            stats[m,stage]=(vals,rk,best)
            if stage=='fit':
                assert winners[m]==best[0]
            if m=='GB' and stage!='frozen':
                assert prof['minimum']>=32
                assert prof['groups']==sum(rec['stops' if stage=='fit' else 'rebuilt_stops'].values())
            assert prof['h_y']+1e-8>=case['joint'][stage]['profile']['h_y']
            if m=='joint' and stage=='rebuilt':
                assert info==row['frozen']
        for cmp,(a,b) in PAIRS.items():
            writer['comparisons'].append(dict(**key,method=m,comparison=cmp,
                **compare(stats[m,a][0],stats[m,b][0])))
        for j,field in enumerate(fields):
            candidate=dict(**key,method=m,field=field,selected=int(j==winners[m]))
            for stage in STAGES:
                vals,rk,best=stats[m,stage]
                candidate[stage]=vals[j]
                candidate[stage+'_rank']=rk[j]
                candidate[stage+'_top']=int(j in best)
            candidate['abs_diff']=abs(candidate['fit']-candidate['frozen'])
            writer['candidates'].append(candidate)
    for m in METHODS:
        row=case[m]
        choice=winners[m]
        out=dict(**key,method=m,prefix='|'.join(prefix),field=fields[choice],n_candidates=len(fields),
                 ari=row['ari'],unseen=rec['unseen_tuple'],unknown_prefix=rec['unknown_prefix'],
                 unknown_candidates=rec['unknown_candidates'],same_gb=int(choice==winners['GB']),
                 same_joint=int(choice==winners['joint']),same_km=int(choice==winners['KM']))
        if m=='GB':
            for tag in ['stops','rebuilt_stops']:
                out.update({tag+'_'+t:v for t,v in rec[tag].items()})
        for stage in STAGES:
            info=row[stage]
            v,rk,best=stats[m,stage]
            j,jr,_=stats['joint',stage]
            gv,gr,_=stats['GB',stage]
            h=info['profile']['h_y']
            hj=case['joint'][stage]['profile']['h_y']
            if m=='joint':
                assert abs(v[choice]-j[choice])<EPS
            assert j[choice]<=info['choice_joint_h']+1e-8 and v[choice]<=info['choice_h']+1e-8
            terms=dict(**info['profile'],choice_gain=v[choice],choice_h=info['choice_h'],
                       choice_joint=j[choice],choice_joint_h=info['choice_joint_h'],
                       joint_zero=int(j[choice]<=EPS),determined=int(info['choice_joint_h']<=EPS),
                       choice_gb=gv[choice],rank_joint=jr[choice],rank_gb=gr[choice],
                       lost=h-hj,gap=v[choice]-j[choice],rank=rk[choice],
                       joint_winner=j[winners['joint']],joint_winner_here=v[winners['joint']],
                       top=fields[best[0]],top_count=len(best),top_gain=v.max(),
                       matched=int(info['profile']['groups']==case['GB'][stage]['profile']['groups']))
            out.update({stage+'_'+k:v for k,v in terms.items()})
        writer['choices'].append(out)


def control_rows(audit,case,key):
    """Use the strongest single control on fit only, then inspect both choices on frozen."""
    methods=case['methods']
    prefix=case['prefix']
    candidates=case['candidates']
    gb=methods['GB']['selected']
    deltas=[audit['fit'][gb][name] for name in prefix]
    control=prefix[int(np.flatnonzero(np.array(deltas)<=min(deltas)+EPS)[0])]
    out=[]
    for m in METHODS:
        winner=methods[m]['selected']
        for name in prefix:
            rec=dict(**key,k=8,method=m,field=winner,control=name,chosen_control=int(name==control))
            for stage in ['fit','frozen']:
                v=audit[stage][winner]
                raw=methods['GB'][stage]['gains'][candidates.index(winner)]
                assert abs(raw-v['GB']) < 1e-8
                rec[stage+'_gb']=raw
                rec[stage+'_with']=v[name]
                rec[stage+'_drop']=raw-v[name]
            out.append(rec)
    return out


def unpack(data):
    cfg=data['config.json']; fin=data['done.json']
    audit=data['audit.json']
    for name,sha in cfg['sha256'].items():
        verified_source("p2", name, sha)
    assert digest(ROOT/'scripts/p2_audit.py')==audit['audit_sha256']
    smoke=cfg['smoke']
    p1=json.loads((P1/'checks.json').read_text(encoding='utf8'))
    splits=pd.read_csv(P1/'samples.csv').set_index(['ds','seed','fold','p'])
    ref=pd.read_csv(P1/'class_support.csv').set_index(['ds','seed','fold','p','label'])
    checks={tuple(row[k] for k in KEY):row for row in audit['rows']}
    assert len(checks)==fin['directions']
    assert list(cfg['methods'])==list(METHODS)
    assert cfg['budgets']=={'X':[5,8],'Edge':[5,8,12]}
    assert cfg['scales']==[1,3,100] and cfg['seeds']==[42,123,2024,3407,7777]
    assert cfg['tol']==EPS
    result={name:[] for name in ['samples','support','choices','comparisons','candidates','rf','classes','controls']}
    model_count=0
    for ds,seed,fold in itertools.product(['X','Edge'],cfg['seeds'],[1,2,3]):
        if smoke and (seed,fold)!=(42,1):
            continue
        base=f'{ds}/{seed}_{fold}'
        reg=data[base+'/split.json']
        labs=reg['labels']
        assert labs==cfg['data'][ds]['labels']
        assert cfg['data'][ds]['source_sha256']==p1['sampling'][ds]['source_sha256']
        assert cfg['data'][ds]['n']=={'X':820834,'Edge':157800}[ds]
        prev_a=prev_b=np.zeros(len(labs),dtype=int)
        for sample in reg['samples']:
            p=sample['p']
            ref_key=(ds,seed,fold,p)
            frozen=splits.loc[ref_key]
            assert reg['source_sampling']==frozen.indices_sha256 and reg['source_split']==frozen.split_sha256
            assert sample['n']==frozen.n
            a,b=map(np.asarray,[sample['a'],sample['b']])
            assert (a>=prev_a).all() and (b>=prev_b).all() and abs(a.sum()-b.sum())<=1
            prev_a,prev_b=a,b
            assert (a+b).tolist()==[int(ref.loc[ref_key+(name,),'train']) for name in labs]
            if smoke and p==100:
                continue
            for side in ('A','B'):
                fit,val=(a,b) if side=='A' else (b,a)
                key=dict(ds=ds,seed=seed,fold=fold,p=p,side=side)
                av=checks[tuple(key[c] for c in KEY)]
                r=data[f'{base}/{p}/{side}.json']
                assert all(r[q]==t for q,t in key.items())
                assert np.flatnonzero(fit==0).tolist()==r['missing_fit']
                assert np.flatnonzero(val==0).tolist()==r['missing_valid']
                assert len(set(r['order']))==max(cfg['budgets'][ds])
                assert set(r['order'])<=set(r['names'])
                result['samples'].append(dict(**key,n_fit=fit.sum(),n_valid=val.sum(),p1_n=sample['n'],
                    nfields=len(r['names']),missing_fit=len(r['missing_fit']),missing_valid=len(r['missing_valid']),
                    n_groups_fit=sample['ga' if side=='A' else 'gb'],tv=sample['tv'],
                    unknown_columns=sum(v>0 for v in r['unknown_by_column'].values()),
                    unseen_cells=sum(r['unknown_by_column'].values())*val.sum(),
                    half_seed=reg['state'],split_digest=reg['digest'],source_sampling=reg['source_sampling'],
                    source_split=reg['source_split'],record_sha256=av['record_sha256'],**r['time']))
                for i,lab in enumerate(labs):
                    result['support'].append(dict(**key,label=lab,fit=fit[i],valid=val[i]))
                for k in cfg['budgets'][ds]:
                    rec=r['cases'][str(k)]
                    assert rec['prefix']==r['order'][:k-1]
                    assert rec['candidates']==[f for f in r['names'] if f not in rec['prefix']]
                    case_records(rec,dict(**key,k=k),fit.sum(),val.sum(),result)
                case=r['cases']['8']
                rf,cls=rf_rows(r,labs,val,case,key)
                model_count+=len(r['rf']['models'])
                result['rf'].extend(rf)
                result['classes'].extend(cls)
                result['controls'].extend(control_rows(av,case,key))
    tables={name:pd.DataFrame(rows) for name,rows in result.items()}
    assert model_count==fin['rf_models'] and len(tables['rf'])==fin['directions']*10
    assert len(tables['samples'])==fin['directions']==(8 if smoke else 180)
    assert len(tables['choices'])==fin['comparisons']==(80 if smoke else 1800)
    assert len(tables['controls'])==fin['directions']*4*7
    assert len(tables['comparisons'])==fin['comparisons']*3
    assert not tables['choices'].duplicated(KEY+['k','method']).any()
    return tables


def paired(df,cols,metrics):
    """Use common valid directions before averaging. Never compare different denominators."""
    key=cols+['seed','fold','side']
    gb=df[df.method=='GB'].set_index(key)
    rows=[]
    for name in ('joint','KM','Tree'):
        other=df[df.method==name].set_index(key).reindex(gb.index)
        diffs=gb[metrics]-other[metrics]
        diff=diffs.reset_index()
        diff['baseline']=name
        rows.append(diff)
    allrows=pd.concat(rows,ignore_index=True)
    keys=cols+['baseline']
    seeds,overall=aggregate(allrows,keys,metrics)
    res=overall.set_index(keys)
    counts=allrows.groupby(keys)[metrics].count().add_suffix('_n')
    wins=seeds.groupby(keys)[metrics].agg(lambda v:int((v>EPS).sum())).add_suffix('_higher')
    losses=seeds.groupby(keys)[metrics].agg(lambda v:int((v< -EPS).sum())).add_suffix('_lower')
    return seeds,res.join(counts).join(wins).join(losses).reset_index()


def summarize(t):
    cm=t['comparisons']
    metrics=['mae','rho','first','unique_hit','informative_hit','random_hit','overlap',
             'choice_abs_change','choice_change','left_choice_gap','choice_next_rank']
    key=CONDITION+['comparison','method']
    seeds,summary=aggregate(cm,key,metrics)
    counts=['rho_valid','unique','left_tied','right_tied','left_const','right_const','left_zero','right_zero']
    detail=cm.groupby(key)[counts].sum()
    detail['n']=cm.groupby(key).size()
    detail['first_n']=cm.groupby(key)['first'].sum()
    detail['unique_correct']=cm.groupby(key)['unique_hit'].sum().astype(int)
    t['stability_seeds']=seeds
    t['stability']=summary.merge(detail.reset_index(),on=key,validate='one_to_one')
    t['paired_seeds'],t['paired']=paired(cm,CONDITION+['comparison'],['rho','mae','first','random_hit','left_choice_gap'])
    r=t['rf']
    key=CONDITION+['mode','method']
    t['rf_seeds'],t['rf_summary']=aggregate(r,key,['macro_f1','present_f1','u','d','relative_pct','vs_km','vs_tree','far'])
    t['rf_paired_seeds'],t['rf_paired']=paired(r,CONDITION+['mode'],['u','present_f1','far'])
    c=t['classes']
    t['class_seeds'],t['class_summary']=aggregate(c,key+['label'],['f1','delta_pp','contribution','recall'])
    # All classes, including absent labels, enter Macro-F1 with a zero denominator set to zero.
    totals=t['class_summary'].groupby(key).contribution.sum().sort_index()
    np.testing.assert_allclose(totals,t['rf_summary'].set_index(key).sort_index().d,atol=1e-9)
    ch=t['choices']
    ck=CONDITION+['method']
    cmetrics=['ari','unseen','unknown_prefix','unknown_candidates','same_joint','same_gb','same_km']
    cmetrics += [stage+'_'+n for stage in STAGES for n in (
        'small','varying_mass','mixed_mass','choice_gain','choice_joint','choice_joint_h','joint_zero',
        'determined','rank_joint','rank_gb','choice_gb','lost','gap','top_gain','matched','h_y',
        'joint_winner','joint_winner_here')]
    t['choice_seeds'],cs=aggregate(ch,ck,cmetrics)
    details=ch.groupby(ck).agg(n=('side','size'),groups=('fit_groups','median'),
              groups_frozen=('frozen_groups','median'),groups_rebuilt=('rebuilt_groups','median'),
              same_joint_n=('same_joint','sum'),same_gb_n=('same_gb','sum'),same_km_n=('same_km','sum'),
              fit_joint_zero_n=('fit_joint_zero','sum'),frozen_joint_zero_n=('frozen_joint_zero','sum'),
              fit_determined_n=('fit_determined','sum'),frozen_determined_n=('frozen_determined','sum'))
    t['choice_summary']=cs.merge(details.reset_index(),on=ck,validate='one_to_one')
    t['fields']=ch.groupby(ck+['field']).agg(n=('side','size'),fit_gain=('fit_choice_gain','mean'),
            frozen_gain=('frozen_choice_gain','mean'),frozen_joint=('frozen_choice_joint','mean'),
            frozen_zero=('frozen_joint_zero','sum'),frozen_determined=('frozen_determined','sum')).reset_index()
    controls=t['controls'].query('chosen_control==1')
    t['control_seeds'],t['control_summary']=aggregate(controls,ck,
          ['fit_gb','fit_with','fit_drop','frozen_gb','frozen_with','frozen_drop'])
    assert len(controls)==len(t['samples'])*4
    t['sample_summary']=t['samples'].groupby(['ds','p']).agg(directions=('side','size'),
            fit_min=('n_fit','min'),fit_max=('n_fit','max'),tv=('tv','mean'),
            missing=('missing_fit',lambda z:int((z>0).sum())),
            with_unknown=('unknown_columns',lambda z:int((z>0).sum())),
            min_fields=('nfields','min'),max_fields=('nfields','max')).reset_index()


def build(source,out,smoke=False):
    data=json.loads(gzip.decompress(source.read_bytes()))
    assert bool(data['config.json']['smoke'])==smoke
    tables=unpack(data)
    summarize(tables)
    out.mkdir(exist_ok=True,parents=True)
    for name,df in tables.items():
        df.to_csv(out/(name+'.csv'),index=False)
    info=dict(config=data['config.json'],done=data['done.json'],run=source.parent.name,
              audit_sha256=data['audit.json']['audit_sha256'],derived_sha256=digest(source),
              report_sha256=digest(Path(__file__)),rows={k:len(t) for k,t in tables.items()})
    (out/'checks.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf8')
    print(info['rows'])


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('snapshot',type=Path)
    ap.add_argument('out',type=Path)
    ap.add_argument('--smoke',action='store_true')
    args=ap.parse_args()
    build(args.snapshot,args.out,args.smoke)

