"""Audit and summarize all P1 conditions. Reads a run directory or a JSON gzip snapshot."""
import argparse
import gzip
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SAFE = ROOT/'verified'/'safe_full'
PREVIOUS = ROOT/'verified'/'complement_20261231_231348'
DS = ('X','Edge')
SEEDS = (42,123,2024,3407,7777)
P = (1,3,10,30,100)
K = (5,8,12)
METHODS = ('prefix','CMIM','joint','GB','GB_min','KM','Tree')
BRANCH = ('refit','locked')
RF = ('scaled','full')
FOLD = ['ds','seed','fold']
CELL = FOLD+['p','k','branch']
PAIR = ['ds','branch','rf','k','p']
EPS = 1e-9


def load(src, partial=False):
    if src.is_file():
        with gzip.open(src,'rt',encoding='utf8') as handle:
            return json.load(handle)
    paths = ['config.json','sampling_checks.json','*/*/sample.json','*/*/*/fit.json',
             '*/*/*/picks_*.json','*/*/links.json','done.json']
    if not partial:
        paths.append('*/*/*/eval/*.json')
    d = {}
    for glob in paths:
        for f in src.glob(glob):
            row=json.loads(f.read_text(encoding='utf8'))
            if f.name=='fit.json':
                row.pop('params',None)
            d[f.relative_to(src).as_posix()] = row
    return d


def sample_audit(data):
    config = data['config.json']
    assert not config['smoke'] and tuple(config['scales'])==P and tuple(config['budgets'])==K
    assert tuple(config['seeds'])==SEEDS
    frozen = pd.read_csv(SAFE/'splits.csv').query("protocol=='cv3' and partition=='test'").set_index(FOLD)
    samples, support = [],[]
    for ds,s,f in itertools.product(DS,SEEDS,(1,2,3)):
        base=f'{ds}/{s}_{f}'
        rec=data[base+'/sample.json']
        ref=frozen.loc[(ds,s,f)]
        assert rec['split_sha256']==ref.sha256 and rec['test']==ref.n
        assert rec['dev']+rec['test']==dict(X=820834,Edge=157800)[ds]
        check=data['sampling_checks.json'][ds]
        assert any(z['seed']==s and z['fold']==f and z["indices_sha256"]==rec["indices_sha256"]
                   and z["split_sha256"]==rec['split_sha256'] for z in check['audit'])
        last=np.zeros(len(rec['labels']),dtype=int)
        assert [a['p'] for a in rec['samples']]==list(P)
        for a in rec['samples']:
            p=a['p']
            counts=np.array(a['counts'])
            assert (counts>=last).all() and counts.sum()==a['n']
            last=counts
            assert abs(a['n']-rec['dev']*p/100)<=.5
            info=data[base+f'/{p}/fit.json']
            assert len(set(info['order']))==12
            samples.append(dict(ds=ds,seed=s,fold=f,p=p,dev=rec['dev'],test=rec['test'],
                 sample_seed=rec['sample_seed'],group_max=rec['group_max'],
                 **{k:v for k,v in a.items() if k not in ('counts','p')},
                 missing_names='|'.join(np.array(rec['labels'])[counts==0]),fields=len(info['names']),
                 cmim_order='|'.join(info['order']),cmim_s=info['cmim_seconds'],prep_total_s=info['total_seconds'],
                 split_sha256=rec['split_sha256'],indices_sha256=rec['indices_sha256']))
            for j,name in enumerate(rec['labels']):
                assert rec['test_counts'][j]==ref[name]
                support.append(dict(ds=ds,seed=s,fold=f,p=p,label=name,rare=j in rec['rare'],
                           train=int(counts[j]),test=rec['test_counts'][j]))
    sa=pd.DataFrame(samples)
    summary=sa.groupby(['ds','p']).agg(n_min=('n','min'),n_max=('n','max'),n_mean=('n','mean'),
                 actual_min=('actual','min'),actual_max=('actual','max'),missing_folds=('missing',lambda v:(v>0).sum()),
                 missing_max=('missing','max'),groups=('groups','median'),tv=('tv','mean'),
                 fields_min=('fields','min'),fields_max=('fields','max'),cmim_s=('cmim_s','median')).reset_index()
    return sa,pd.DataFrame(support),summary


def picks(data):
    rows=[]
    for ds,s,f,p,k in itertools.product(DS,SEEDS,(1,2,3),P,K):
        base=f'{ds}/{s}_{f}'
        b=data[base+f'/{p}/picks_{k}.json']
        names=data[base+f'/{p}/fit.json']['names']
        for branch in BRANCH:
            src=p if branch=='refit' else 1
            expected=data[base+f'/{src}/fit.json']['order']
            ent=b[branch]
            assert 'reason' not in ent and ent['prefix']==expected[:k-1]
            assert set(ent['prefix']).issubset(names) and len(names)>=k
            assert tuple(a['method'] for a in ent['rows'])==METHODS
            joint=ent['rows'][2]
            gb=ent['rows'][3]
            assert gb['parent']['groups']<=joint['parent']['groups']
            assert gb['parent']['minimum']>=32 and sum(gb['stops'].values())==gb['parent']['groups']
            for r in ent['rows']:
                m=r['method']
                if m=='CMIM' and (branch=='refit' or p==1):
                    assert r['field']==expected[k-1]
                if m!='prefix':
                    assert r['field'] in names and r['field'] not in ent['prefix']
                    assert abs(r['parent']['h_y']-r['child']['h_y']-r['score'])<1e-8
                    assert 1<=r['ties']<=len(names)-k+1
                    assert r['child']['unseen']+1e-12>=r['parent']['unseen']
                row=dict(ds=ds,seed=s,fold=f,p=p,k=k,branch=branch,prefix='|'.join(ent['prefix']),
                         candidates=len(names)-k+1,**{j:v for j,v in r.items() if j not in ('parent','child','stops')})
                for block in ('parent','child','stops'):
                    row.update({block+'_'+j:v for j,v in r.get(block,{}).items()})
                row['same_gb']=r['field']==gb['field']
                row['same_joint']=r['field']==joint['field']
                row['same_cmim']=r['field']==ent['rows'][1]['field']
                ref=data[base+f'/100/picks_{k}.json'][branch]
                ref_field=next(z['field'] for z in ref['rows'] if z['method']==m)
                row['same_full_pick']=r['field']==ref_field
                row['full_pick_available']=ref_field in names and ref_field not in ent['prefix']
                row['same_full_prefix']=set(ent['prefix'])==set(ref['prefix'])
                row['matched']=r['parent']['groups']==r['target'] if 'target' in r else np.nan
                row['selection_s']=r['fit_s']+r['score_s']
                rows.append(row)
    df=pd.DataFrame(rows)
    assert not df.duplicated(CELL+['method']).any()
    assert df.groupby(CELL).prefix.nunique().eq(1).all()
    locked=df.query("branch=='locked'").groupby(FOLD+['k']).prefix.nunique()
    assert locked.eq(1).all()
    assert df.query('p==1').groupby(FOLD+['k','method']).field.nunique(dropna=False).eq(1).all()
    prev=pd.read_csv(PREVIOUS/'partitions.csv')
    prev=prev[prev.k.isin(K)&prev.method.isin(METHODS)]
    both=df.query("branch=='refit' and p==100").merge(prev,on=FOLD+['k','method'],validate='one_to_one')
    assert len(both)==len(prev)==330
    assert (both.prefix_x==both.prefix_y).all() and (both.field_x==both.field_y).all()
    assert np.allclose(both.score,both.train_score,atol=1e-8,rtol=0)
    # GB_min conditions on the minimizing field as well as the ball.
    plain=both.method!='GB_min'
    assert (both.parent_groups[plain]==both.groups[plain]).all()
    return df


def partition_summary(df):
    d=df[df.method!='prefix'].copy()
    d['any_tie']=d.ties>1
    d['zero']=d.score<=1e-10
    stats=d.groupby(['ds','branch','k','p','method']).agg(
        groups=('parent_groups','median'),group_min=('parent_minimum','min'),
        group_median=('parent_median','median'),group_p90=('parent_p90','median'),
        group_max=('parent_maximum','max'),small=('parent_small_mass','mean'),
        singleton_frac=('parent_singleton_frac','mean'),unseen=('parent_unseen','mean'),
        h_y=('parent_h_y','mean'),child_groups=('child_groups','median'),
        child_small=('child_small_mass','mean'),child_singleton_frac=('child_singleton_frac','mean'),
        child_unseen=('child_unseen','mean'),tie_folds=('any_tie','sum'),
        zero_folds=('zero','sum'),score=('score','mean'),median_ties=('ties','median'),
        match_gb=('same_gb','sum'),match_joint=('same_joint','sum'),same_cmim=('same_cmim','sum'),
        same_full_pick=('same_full_pick','sum'),full_pick_available=('full_pick_available','sum'),
        same_full_prefix=('same_full_prefix','sum'),
        matched_groups=('matched',lambda x: x.sum(min_count=1)),
        select_s=('selection_s','median'),fit_s=('fit_s','median'),score_s=('score_s','median'))
    return stats.reset_index()



PERF=['macro_f1','rare','far','attack','loss_bits','zero_true']


def evaluations(data,sel):
    """Expand only actual method links. One fit may serve multiple comparisons."""
    links=[]
    evals=[]
    classes=[]
    frozen=json.loads((SAFE/'checks.json').read_text(encoding='utf8'))
    for ds,s,f in itertools.product(DS,SEEDS,(1,2,3)):
        base=f'{ds}/{s}_{f}'
        rec=data[base+'/sample.json']
        names=frozen[ds]['columns']
        needed=set()
        for x in data[base+'/links.json']:
            needed.add((x['rf'],x['tag']))
            for label in (RF if x['p']==100 else ('full',) if x['rf']==100 else ('scaled',)):
                links.append(dict(ds=ds,seed=s,fold=f,p=x['p'],k=x['k'],branch=x['branch'],
                         method=x['method'],rf=label,rf_p=x['rf'],tag=x['tag']))
        for rp,tag in sorted(needed):
            raw=data[f'{base}/{rp}/eval/{tag}.json']
            cm=np.array(raw['cm'],dtype=int)
            assert (cm>=0).all() and np.array_equal(cm.sum(1),rec['test_counts'])
            recall=cm.diagonal()/cm.sum(1)
            f1=(2*cm.diagonal()/(cm.sum(1)+cm.sum(0))).mean()
            rare=recall[rec['rare']].mean()
            far=1-recall[0]
            attack=cm[1:,1:].sum()/cm[1:].sum()
            np.testing.assert_allclose([f1,rare,far,attack],[raw['macro_f1'],raw['rare_attack_macro_recall'],
                                      raw['normal_far'],raw['attack_recall']],rtol=0,atol=1e-12)
            np.testing.assert_allclose(recall,raw['recall'],rtol=0,atol=1e-12)
            key=dict(ds=ds,seed=s,fold=f,rf_p=rp,tag=tag)
            cols=[data[f'{base}/{rp}/fit.json']['names'][i] for i in raw['cols']]
            assert cols==[names[int(j)] for j in tag.split('-')]
            evals.append(dict(**key,fields='|'.join(cols),macro_f1=f1,rare=rare,far=far,attack=attack,
                         loss_bits=raw['loss_bits'],zero_true=raw['zero_true'],fit_s=raw['fit_s'],
                         predict_s=raw['predict_s']))
            for i,label in enumerate(rec['labels']):
                classes.append(dict(**key,label=label,support=rec['test_counts'][i],
                           correct=cm[i,i],recall=recall[i],rare=i in rec['rare']))
    ev=pd.DataFrame(evals)
    assert len(ev)==data['done.json']['evaluations']==sum(k.endswith('.json') and '/eval/' in k for k in data)
    assert np.isfinite(ev[PERF]).all().all()
    keys=CELL+['method']
    results=pd.DataFrame(links).merge(ev,on=FOLD+['rf_p','tag'],validate='many_to_one')
    assert len(results)==2*len(sel) and not results.duplicated(keys+['rf']).any()
    assert results.query("rf=='full'").rf_p.eq(100).all()
    small=results.query("rf=='scaled'")
    assert small.rf_p.eq(small.p).all()
    results=results.merge(sel[keys+['prefix','field']],on=keys,validate='many_to_one')
    for t in results.itertuples():
        fields=t.prefix.split('|')+([t.field] if t.method!='prefix' else [])
        assert set(t.fields.split('|'))==set(fields) and len(fields)==len(set(fields))
    del results['fields']
    # Paired copies must agree when the 1% prefix or 100% RF is shared.
    assert results.query('p==1').groupby(FOLD+['k','rf','method']).tag.nunique().eq(1).all()
    assert results.query('p==100').groupby(CELL+['method']).macro_f1.nunique().eq(1).all()
    assert results.query("branch=='locked' and rf=='full' and method=='prefix'").groupby(
        FOLD+['k']).macro_f1.nunique().eq(1).all()
    prev=pd.read_csv(PREVIOUS/'scores.csv').query("model=='RF'")
    prev=prev[prev.method.isin(METHODS)]
    old=results.query("branch=='refit' and p==100 and k==5 and rf=='scaled'").merge(
        prev,on=FOLD+['k','method'],validate='one_to_one')
    assert len(old)==210
    assert old.field_x.fillna('').eq(old.field_y.fillna('')).all()
    for i,j in [('macro_f1_x','macro_f1_y'),('rare','rare_attack_macro_recall'),
                ('far','normal_far'),('loss_bits_x','loss_bits_y')]:
        np.testing.assert_allclose(old[i],old[j],atol=1e-8,rtol=0)
    frozen_rf=pd.read_csv(SAFE/'scores.csv')
    frozen_rf=frozen_rf.query("protocol=='cv3' and model=='RF' and mode=='CMIM'").copy()
    frozen_rf.k=pd.to_numeric(frozen_rf.k)
    check=results.query("branch=='refit' and p==100 and rf=='scaled' and method=='CMIM'").merge(
        frozen_rf,on=FOLD+['k'],validate='one_to_one')
    assert len(check)==90
    for i,j in [('macro_f1_x','macro_f1_y'),('rare','rare_attack_macro_recall'),('far','normal_far')]:
        np.testing.assert_allclose(check[i],check[j],atol=1e-8,rtol=0)
    assert all(set((r.prefix+'|'+r.field).split('|'))==set(r.fields.split('|')) for r in check.itertuples())
    return ev,pd.DataFrame(classes),results


def paired_metrics(folds):
    """x100 denotes percentage points, all paired within outer seed."""
    key=PAIR+['seed']
    assert folds.groupby(key+['method']).size().eq(3).all()
    seeds=folds.groupby(key+['method'])[PERF].mean().reset_index()
    def attach(base):
        ref=seeds[seeds.method==base].set_index(key).macro_f1
        return seeds.set_index(key).index.map(ref).to_numpy(dtype=float)
    for baseline,name in [('prefix','u'),('joint','d'),('CMIM','vs_cmim'),('KM','vs_km'),('Tree','vs_tree')]:
        seeds[name]=100*(seeds.macro_f1-attach(baseline))
    sid=[i for i in key if i!='p']+['method']
    full=seeds[seeds.p==100][sid+['u','d','macro_f1']].rename(columns={
        'u':'u100','d':'d100','macro_f1':'f100'})
    seeds=seeds.merge(full,on=sid,validate='many_to_one')
    seeds['du']=seeds.u-seeds.u100
    seeds['dd']=seeds.d-seeds.d100
    seeds['df1']=100*(seeds.macro_f1-seeds.f100)
    short=seeds[seeds.k==5]
    kid=[i for i in key if i!='k']+['method']
    seeds=seeds.merge(short[kid+['d','u']].rename(columns={'d':'d5','u':'u5'}),on=kid,validate='many_to_one')
    seeds['dk']=seeds.d-seeds.d5
    seeds['uk']=seeds.u-seeds.u5
    values=PERF+['u','d','vs_cmim','vs_km','vs_tree','du','dd','df1','dk','uk']
    grouped=seeds.groupby(PAIR+['method'])
    assert grouped.size().eq(5).all() and np.isfinite(seeds[values]).all().all()
    summary=grouped[values].mean().join(grouped[values].std().add_suffix('_sd'))
    for col in ['u','d','vs_cmim','vs_km','vs_tree','du','dd','dk','uk','df1']:
        summary[col+'_wins']=grouped[col].apply(lambda a: int((a>EPS).sum()))
        summary[col+'_losses']=grouped[col].apply(lambda a: int((a< -EPS).sum()))
        summary[col+'_ties']=5-summary[col+'_wins']-summary[col+'_losses']
    # U_gb and U_joint share the same prefix. Distinguish level vs. change.
    gb=seeds[seeds.method=='GB'].set_index(key)
    joint=seeds[seeds.method=='joint'].set_index(key)
    np.testing.assert_allclose(gb.d,gb.u-joint.u,atol=1e-10)
    np.testing.assert_allclose(gb.dd,gb.du-joint.du,atol=1e-10)
    contrasts=gb[['d','dd','dk','vs_cmim','vs_tree','vs_km']].copy()
    contrasts['u_gb']=gb.u
    contrasts['u_joint']=joint.u
    contrasts['du_joint']=joint.du
    contrasts['du_gb']=gb.du
    contrasts['u_joint100']=joint.u100
    contrasts['f1_joint']=joint.macro_f1
    contrasts['f1_gb']=gb.macro_f1
    contrasts['f1_prefix']=joint.macro_f1-joint.u/100
    contrasts['relative_joint_pct']=gb.d/joint.macro_f1.replace(0,np.nan)
    for m in ['rare','far','loss_bits']:
        contrasts[m+'_gb']=gb[m]
        contrasts[m+'_joint']=joint[m]
    flags=pd.DataFrame(index=contrasts.index)
    flags['joint_nonpos']=joint.u<=EPS
    flags['joint_drop']=joint.du< -EPS
    flags['joint_cross']=(joint.u100>EPS)&(joint.u<=EPS)
    flags['gb_leads']=gb.d>EPS
    flags['gap_improves']=gb.dd>EPS
    flags['simultaneous']=flags.joint_drop & flags.gb_leads & flags.gap_improves
    flags['gb_positive']=gb.u>EPS
    flags['gb_beats_both']=(gb.vs_km>EPS)&(gb.vs_tree>EPS)
    flags['gb_leads_long']=gb.dk>EPS
    decision=contrasts.groupby(PAIR).mean().join(flags.groupby(PAIR).sum().add_suffix('_seeds'))
    decision['joint_no_gain']=decision.u_joint<=EPS
    decision['positive_to_nonpositive']=decision.joint_no_gain & (decision.u_joint100>EPS)
    decision['joint_degraded']=decision.du_joint< -EPS
    decision['mean_pass']=decision.joint_degraded & (decision.d>EPS)&(decision.dd>EPS)
    decision['consistent']=decision.mean_pass & (decision.simultaneous_seeds>=4)
    decision['both_controls']=decision.consistent & (decision.vs_tree>EPS)&(decision.vs_km>EPS)
    return seeds,summary.reset_index(),contrasts.join(flags).reset_index(),decision.reset_index()


def control_comparisons(seeds, decision):
    """Apply the three GB-vs-joint conditions to the other rankers as a diagnostic."""
    key = PAIR + ['seed']
    joint = seeds[seeds.method=='joint'][key+['du']].rename(columns={'du':'du_joint'})
    comp = seeds[seeds.method.isin(['GB','KM','Tree','CMIM','GB_min'])].merge(
        joint,on=key,validate='many_to_one')
    comp['simultaneous'] = (comp.du_joint < -EPS) & (comp.d > EPS) & (comp.dd > EPS)
    table = comp.groupby(PAIR+['method']).agg(u=('u','mean'), d=('d','mean'), dd=('dd','mean'),
        du_joint=('du_joint','mean'), simultaneous_seeds=('simultaneous','sum')).reset_index()
    table['mean_pass'] = (table.du_joint < -EPS) & (table.d > EPS) & (table.dd > EPS)
    table['consistent'] = table.mean_pass & (table.simultaneous_seeds >= 4)
    columns = ['mean_pass','simultaneous_seeds','consistent']
    pd.testing.assert_frame_equal(table[table.method=='GB'].set_index(PAIR)[columns].sort_index(),
                                  decision.set_index(PAIR)[columns].sort_index(), check_dtype=False)
    return table


def joint_support_summary(sel, path):
    """Validate an optional post-hoc support audit against the actual selected fields."""
    audit = pd.read_csv(path)
    cols = CELL + ['parent_groups','parent_h_y','score','ties','candidates','field']
    reference = sel.loc[sel.method=='joint',cols].merge(
        sel.loc[sel.method=='GB',CELL+['field','score']].rename(
            columns={'field':'gb_pick','score':'gb_score'}), on=CELL, validate='one_to_one')
    z = reference.merge(audit,on=CELL,validate='one_to_one')
    assert len(z) == len(reference) == len(audit)
    assert z.groups.eq(z.parent_groups).all()
    assert z.field.eq(z.joint_field).all() and z.gb_pick.eq(z.gb_field).all()
    assert (z.gb_under_joint <= z.score+1e-9).all()
    assert (z.gb_under_joint <= z.gb_cond_entropy+1e-9).all()
    z['gb_zero'] = z.gb_under_joint <= 1e-10
    z['gb_determined'] = z.gb_cond_entropy <= 1e-10
    assert ((z.varying_n <= z.mixed_n) & (z.mixed_n <= z.n)).all()
    assert z.zero.eq((z.score <= 1e-10) & (z.ties == z.candidates)).all()
    assert z.loc[z.varying==0,'zero'].all()
    np.testing.assert_allclose(z[['parent_h_y','score','gb_score']].values,
                               z[['h_joint','top_gain','gb_top_gain']].values,
                               atol=1e-9,rtol=0)
    return z.groupby(['ds','branch','k','p']).agg(
        mixed_mass=('mixed_mass','mean'),varying_mass=('varying_mass','mean'),
        varying_min=('varying_n','min'),varying_median=('varying_n','median'),
        varying_max=('varying_n','max'),top_gain=('top_gain','mean'),
        remaining_cmi=('remaining_cmi','mean'),zero_folds=('zero','sum'),
        gb_top_gain=('gb_top_gain','mean'),gb_under_joint=('gb_under_joint','mean'),
        gb_zero_folds=('gb_zero','sum'),gb_determined_folds=('gb_determined','sum')).reset_index()


def diagnostics(sel,folds):
    """Post-hoc subsets are fold descriptions, not additional independent runs."""
    values = folds.pivot(index=CELL+['rf'],columns='method',values='macro_f1').reset_index()
    joint = sel[sel.method=='joint'][CELL+['score','ties','candidates','parent_small_mass','parent_unseen']]
    a=values.merge(joint,on=CELL,validate='many_to_one')
    a['joint_zero']=(a.score<=1e-10)&(a.ties==a.candidates)
    a['u_joint']=100*(a.joint-a.prefix)
    a['u_gb']=100*(a.GB-a.prefix)
    a['d']=100*(a.GB-a.joint)
    a['vs_km']=100*(a.GB-a.KM)
    a['vs_tree']=100*(a.GB-a.Tree)
    a['gb_min_vs_gb']=100*(a.GB_min-a.GB)
    a['joint_nonpos']=a.u_joint<=EPS
    a['gb_higher']=a.d>EPS
    a['gb_lower']=a.d< -EPS
    for name in ('KM','Tree'):
        b=sel[sel.method==name][CELL+['matched']].rename(columns={'matched':name+'_matched'})
        a=a.merge(b,on=CELL,validate='many_to_one')
    groups=a.groupby(PAIR+['joint_zero']).agg(n=('seed','size'),seeds=('seed','nunique'),
        u_joint=('u_joint','mean'),u_gb=('u_gb','mean'),d=('d','mean'),vs_km=('vs_km','mean'),
        vs_tree=('vs_tree','mean'),joint_nonpos=('joint_nonpos','sum'),gb_wins=('gb_higher','sum'),
        gb_losses=('gb_lower','sum'),small=('parent_small_mass','mean'),unseen=('parent_unseen','mean'))
    return a,groups.reset_index()


def build(src,out,selection_only=False):
    data=load(src,selection_only)
    sample,support,sample_summary=sample_audit(data)
    out.mkdir(parents=True,exist_ok=True)
    tables=dict(samples=sample,sample_summary=sample_summary,class_support=support)
    sel=picks(data)
    tables.update(choices=sel,partitions=partition_summary(sel))
    if not selection_only:
        evaluations_df,cl,folds=evaluations(data,sel)
        seeds,summary,paired,decision=paired_metrics(folds)
        differences,zero=diagnostics(sel,folds)
        controls=control_comparisons(seeds,decision)
        tables.update(evaluations=evaluations_df,classes=cl,folds=folds,seeds=seeds,comparators=controls,
                      summary=summary,paired=paired,decision=decision,
                      fold_differences=differences,zero_subgroups=zero)
        if (out/'joint_support.csv').is_file():
            tables['support_summary']=joint_support_summary(sel,out/'joint_support.csv')
    for name,table in tables.items():
        table.to_csv(out/(name+'.csv'),index=False)
    meta=dict(config=data['config.json'],records={n:len(t) for n,t in tables.items()},
              sampling=data['sampling_checks.json'],finished=data.get('done.json'),
              previous_selection_checks=330)
    if not selection_only:
        meta.update(safe_full_cmim_checks=90,complement_rf_checks=210)
    (out/'checks.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding='utf8')
    print(meta['records'])


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('run',type=Path)
    ap.add_argument('out',type=Path)
    ap.add_argument('--selection-only',action='store_true')
    args=ap.parse_args()
    build(args.run,args.out,args.selection_only)

