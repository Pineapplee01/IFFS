"""Post-run comparisons using already selected fields and existing P1/P2 confusion matrices."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from reports.crossfit_report import ROOT, P1, KEY, METHODS, EPS, aggregate, class_metrics, digest


def attribute_field_gaps(joined):
    """Split the observed mean difference by GB pick, with a common denominator.

    Each method pair is repeated for every label in joined. Use one row per
    direction before weighting. These are descriptive strata, not interventions.
    """
    keys=['protocol','mode']+KEY
    selected=joined[keys+['field_gb','field_joint','macro_f1_gb','macro_f1_joint']].drop_duplicates()
    assert not selected.duplicated(keys).any()
    selected=selected[selected['mode']=='raw'].copy()
    selected['delta_pp']=100*(selected.macro_f1_gb-selected.macro_f1_joint)
    selected['subset']=np.where(selected.ds=='X',
        np.where(selected.field_gb=='Des_port','Des_port','other'),
        np.where(selected.field_gb.isin(['http.request.method','http.request.version']),'HTTP pair','other'))
    cell=['protocol','ds','p']
    selected['total']=selected.groupby(cell).side.transform('size')
    assert (selected.total==np.where(selected.protocol=='P1',15,30)).all()
    selected['weighted_pp']=selected.delta_pp/selected.total
    agg=selected.groupby(cell+['subset']).agg(
        n=('side','size'),total=('total','first'),mean_pp=('delta_pp','mean'),
        contribution_pp=('weighted_pp','sum')).reset_index()
    totals=selected.groupby(cell).delta_pp.mean()
    assert len(totals)==12
    np.testing.assert_allclose(agg.groupby(cell).contribution_pp.sum(),totals,atol=1e-10)
    return selected,agg


def compare_predictions(out,snapshot,p1_snapshot):
    manifest=json.loads((out/'checks.json').read_text(encoding='utf8'))
    assert digest(snapshot)==manifest['derived_sha256']
    assert digest(p1_snapshot)=='730f6cf169aab938c367518694157b97bf4fab270fce4167a8c46b746929a47a'
    p2=json.loads(gzip.decompress(snapshot.read_bytes()))
    p1=json.loads(gzip.decompress(p1_snapshot.read_bytes()))
    rows=[]; classes=[]
    def record(key,cm):
        ds=key['ds']
        labels=manifest['config']['data'][ds]['labels']
        f1,recall=class_metrics(cm)
        assert len(cm)==len(labels)
        assert abs(key['macro_f1']-f1.mean()) < 1e-9
        if ds=='Edge':
            i,j=labels.index('DDoS_ICMP'),labels.index('DDoS_UDP')
            assert cm[[i,j]].sum()>0
            rows.append(dict(**key,icmp_to_udp=int(cm[i,j]),udp_to_icmp=int(cm[j,i]),
                  pair_n=int(cm[[i,j]].sum()),pair_error=(cm[i,j]+cm[j,i])/cm[[i,j]].sum(),
                  icmp_recall=recall[i],udp_recall=recall[j]))
        for idx,name in enumerate(labels):
            classes.append(dict(**key,label=name,f1=f1[idx],recall=recall[idx],
                          contribution=100*f1[idx]/len(labels)))
    p1scores=pd.read_csv(P1/'folds.csv').query(
        "k==8 and branch=='refit' and rf=='scaled' and p in [1,3,100] and method in ['prefix','GB','joint','KM','Tree']")
    for z in p1scores.itertuples():
        base=f'{z.ds}/{z.seed}_{z.fold}'
        assert p1[base+'/sample.json']['labels']==manifest['config']['data'][z.ds]['labels']
        cm=np.array(p1[f'{base}/{z.p}/eval/{z.tag}.json']['cm'])
        record(dict(protocol='P1',ds=z.ds,seed=z.seed,fold=z.fold,side='outer',p=z.p,
                    method=z.method,mode='raw',field=z.field,macro_f1=z.macro_f1),cm)
    for z in pd.read_csv(out/'rf.csv').itertuples():
        r=p2[f'{z.ds}/{z.seed}_{z.fold}/{z.p}/{z.side}.json']['rf']
        key=r['links'][z.method+'_'+z.mode]
        assert z.tag==key
        cm=np.array(r['models'][key]['cm'])
        record(dict(protocol='P2',ds=z.ds,seed=z.seed,fold=z.fold,side=z.side,p=z.p,
                    method=z.method,mode=z.mode,field=z.field,macro_f1=z.macro_f1),cm)
    pair=pd.DataFrame(rows)
    by_class=pd.DataFrame(classes)
    keys=['protocol','ds','p','mode','method']
    pair_seed,pair_summary=aggregate(pair,keys,['pair_error','icmp_recall','udp_recall'])
    gb=by_class[by_class.method=='GB']
    group=['protocol','mode','label']+KEY
    joined=gb.merge(by_class[by_class.method=='joint'],on=group,validate='one_to_one',suffixes=('_gb','_joint'))
    joined['f1_delta']=100*(joined.f1_gb-joined.f1_joint)
    joined['effect']=joined.contribution_gb-joined.contribution_joint
    ckeys=['protocol','ds','p','mode','label']
    class_seeds,results=aggregate(joined,ckeys,['f1_gb','f1_joint','f1_delta','effect'])
    verify=joined.groupby(['protocol','mode']+KEY)
    np.testing.assert_allclose(verify.effect.sum(),100*(verify.macro_f1_gb.first()-verify.macro_f1_joint.first()),atol=1e-9)
    picks,attribution=attribute_field_gaps(joined)
    return dict(pair_directions=pair,pair_summary=pair_summary,contributions=results,
                p1_p2_fields=picks,p1_p2_attribution=attribution)


def inspect_fields(out):
    ch=pd.read_csv(out/'choices.csv')
    rf=pd.read_csv(out/'rf.csv')
    audit=pd.read_csv(out/'controls.csv').query('chosen_control==1')
    assert not audit.duplicated(KEY+['method']).any()
    keys=KEY+['method','field']
    cols=['prefix','fit_choice_gain','fit_choice_joint','frozen_choice_gain','frozen_choice_joint',
          'frozen_choice_joint_h','fit_determined','frozen_determined','frozen_joint_zero']
    src=ch[ch.k==8][keys+cols].merge(audit[keys+['control','fit_with','frozen_with']],on=keys,validate='one_to_one')
    for mode in ('raw','binned'):
        t=rf[rf['mode']==mode][keys+['u','d']].rename(columns={'u':'u_'+mode,'d':'d_'+mode})
        src=src.merge(t,on=keys,validate='one_to_one')
    assert len(src)==720
    src['raw_minus_binned']=src.u_raw-src.u_binned
    breakdown=src.groupby(['ds','p','method','field']).agg(
        n=('side','size'),u=('u_raw','mean'),d=('d_raw','mean'),u_binned=('u_binned','mean'),
        d_binned=('d_binned','mean'),original_detail=('raw_minus_binned','mean'),
        gain=('frozen_choice_gain','mean'),joint_gain=('frozen_choice_joint','mean'),
        determined=('frozen_determined','sum'),restored=('frozen_with','mean')).reset_index()
    x=src[src.method=='GB'].copy()
    x['type']=np.where(x.ds=='X',np.where(x.field=='Des_port','Des_port','other'),
                   np.where(x.field.isin(['http.request.method','http.request.version']),'HTTP pair','other'))
    x['flip']=x.d_raw-x.d_binned
    typ=x.groupby(['ds','p','type']).agg(n=('side','size'),u=('u_raw','mean'),d=('d_raw','mean'),
          u_binned=('u_binned','mean'),d_binned=('d_binned','mean'),flip=('flip','mean'),
          conditional_h=('frozen_choice_joint_h','mean'),joint_gain=('frozen_choice_joint','mean'),
          gain=('frozen_choice_gain','mean'),restored=('frozen_with','mean')).reset_index()
    # Independently refitting the entire prefix is different from rebuilding only the partition.
    index=['ds','seed','fold','p','k','method']
    cols=index+['prefix','field']
    swapped=ch.loc[ch.side=='A',cols].merge(ch.loc[ch.side=='B',cols],on=index,
                                           suffixes=('_a','_b'),validate='one_to_one')
    swapped['same_prefix']=[set(a.split('|'))==set(b.split('|')) for a,b in zip(swapped.prefix_a,swapped.prefix_b)]
    swapped['same_pick']=swapped.field_a==swapped.field_b
    swapped['same_final']=[set((a+'|'+x).split('|'))==set((b+'|'+y).split('|'))
                       for a,b,x,y in zip(swapped.prefix_a,swapped.prefix_b,swapped.field_a,swapped.field_b)]
    matches=swapped.groupby(['ds','p','k','method'])[['same_prefix','same_pick','same_final']].sum().reset_index()
    assert len(swapped)==900
    return dict(winners=src,field_effects=breakdown,field_types=typ,prefix_refit=matches)


def report(out,snapshot,prior):
    results=compare_predictions(out,snapshot,prior)
    results.update(inspect_fields(out))
    for name,df in results.items():
        df.to_csv(out/(name+'.csv'),index=False)
    print({name:len(df) for name,df in results.items()})


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('report',type=Path)
    ap.add_argument('snapshot',type=Path)
    ap.add_argument('prior',type=Path)
    args=ap.parse_args()
    report(args.report,args.snapshot,args.prior)
