"""C1 post-selection evidence: rank movements, generic copy probes and leaf-level attribution."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from reports.candidate_ablation_report import KEY,CELL,ROOT,sha,EPS,HTTP,DDOS


def rank(v,i):
    return int(1+(v>v[i]+EPS).sum())


def rank_movements(folds,candidates):
    rec=[]
    f=folds.set_index(KEY+['method'])
    for ident,c in candidates[candidates.family=='GB'].groupby(KEY):
        g=f.loc[(*ident,'GB')]
        a=f.loc[(*ident,'GB_guard')]
        j=f.loc[(*ident,'joint')]
        v=f.loc[(*ident,'GB_review')]
        c=c.reset_index(drop=True)
        fields=c.field.tolist()
        raw=c.raw.to_numpy()
        guard=np.where(c.main.to_numpy(bool),.1*raw,raw)
        joint=c.joint.to_numpy()
        ranks={key:fields.index(item.field) for key,item in zip(('orig','guard','joint'),(g,a,j))}
        assert np.isclose(guard.max(),a.score) and np.isclose(joint.max(),j.score)
        t=dict(zip(KEY,ident))
        t.update(prefix=g.prefix,orig=g.field,guard=a.field,joint=j.field,review=v.field,
             orig_http=g.http,guard_http=a.http,guard_near=a.near,
             guard_trigger=g.candidate_guard,guard_changed=int(g.field!=a.field),
             guard_joint=int(a.field==j.field),review_joint=int(v.field==j.field),
             orig_near=g.near,orig_joint_zero=g.joint_zero,guard_joint_zero=a.joint_zero,
             n_candidates=len(c),n_down=int(c.main.sum()),orig_pair=g.pair,guard_pair=a.pair,joint_pair=j.pair,
             orig_u=g.u,guard_u=a.u,joint_u=j.u,review_u=v.u,guard_vs_gb=a.vs_gb,
             review_vs_gb=v.vs_gb,guard_d=a.d,review_d=v.d,orig_d=g.d,
             guard_outer_joint=a.outer_joint,joint_outer_joint=j.outer_joint,
             near_control=a.proxy,near_error=a.outer_err,near_base=a.outer_mode,
             flagged_by_copy=g['copy'],flagged_by_res=g.res,base_type=g.base_type)
        for label,idx in ranks.items():
            z=c.iloc[idx]
            t.update({label+'_B':raw[idx],label+'_J':joint[idx],label+'_adjusted':guard[idx],
                      label+'_rank_B':rank(raw,idx),label+'_rank_J':rank(joint,idx),
                      label+'_rank_guard':rank(guard,idx),label+'_e':z.e,label+'_e0':z.e0,
                      label+'_r':z.r,label+'_R':z.restored,label+'_base':z.base,
                      label+'_support':z.coverage,label+'_ctl_a':z.ctl_a,label+'_ctl_b':z.ctl_b,
                      label+'_main':int(z.main)})
        rec.append(t)
    return pd.DataFrame(rec)


def read_audit(run,out,data,paths):
    raw=json.loads((run/'audit_c1.json').read_text(encoding='utf8'))
    assert raw['script']==sha(ROOT/'scripts/c1_audit.py')
    assert raw['leaves_script']==sha(ROOT/'scripts/p2_leaves.py')
    assert raw['frozen']==hashlib.sha256(json.dumps(data['frozen.json'],ensure_ascii=False).encode()).hexdigest()
    counts=raw['summary']
    assert counts['fits']==data['done.json']['fits']==len(raw['records'])
    assert counts['winner_checks']==sum(z['winners'] for z in raw['records'])
    assert counts['inner_splits']==4*counts['fits']
    assert set(z['folder'] for z in raw['records'])==set(data['folders'])
    rows=[]
    for z in raw['records']:
        ent=data['folders'][z['folder']]
        rec=ent['choices']
        key={k:rec[k] for k in KEY if k!='k'}
        sub=rec['cases']['8']
        assert z['leaves']==sum(sub['stops'].values())
        rows.extend(dict(**key,k=8,**e) for e in z['rows'])
    leaves=pd.DataFrame(rows)
    totals=leaves.groupby(KEY+['stage'])[['mass','loss','gb_B','gb_J','guard_B','guard_J',
                  'j_B','j_J','gb_R','guard_R','j_R']].sum()
    np.testing.assert_allclose(totals.mass,1,atol=1e-9)
    u=totals.xs('fit',level='stage').join(paths.set_index(KEY),lsuffix='_leaf')
    for m,ab in [('gb','orig'),('guard','guard'),('j','joint')]:
        for cond in ('B','J'):
            col=m+'_'+cond
            source=col+'_leaf' if col==ab+'_'+cond else col
            np.testing.assert_allclose(u[source],u[ab+'_'+cond],atol=1e-9)
    x=totals.xs('test',level='stage').join(paths.set_index(KEY),lsuffix='_leaf')
    np.testing.assert_allclose(x.guard_J_leaf,x.guard_outer_joint,atol=1e-9)
    np.testing.assert_allclose(x.j_J,x.joint_outer_joint,atol=1e-9)
    return leaves,counts


def stop_groups(leaves,paths):
    z=leaves.merge(paths[KEY+['guard','joint','orig_http','guard_changed']],on=KEY,validate='many_to_one')
    z['tcp']=z.guard.eq('tcp.checksum')
    subset=[('all',z),('http_orig',z[z.orig_http==1]),('guard_tcp',z[z.tcp])]
    result=[]
    for name,sub in subset:
        keys=['ds','p','stage']
        den=sub[keys+['seed','fold']].drop_duplicates().groupby(keys).size()
        cols=['mass','h','exact_h','loss','gb_B','gb_J','gb_R','guard_B','guard_J','guard_R','j_B','j_J','j_R']
        if sub.empty:
            continue
        for key,g in sub.groupby(keys):
            n=int(den.loc[key])
            for reason,v in g.groupby('reason'):
                t=dict(zip(keys,key))
                t.update(reason=reason,subset=name,folds=n,leaves=int(v.leaves.sum()))
                for col in cols:
                    t[col]=v[col].sum()/n
                    if col in ('loss','gb_B','guard_B','guard_J','j_B','j_J'):
                        t[col+'_share']=v[col].sum()/g[col].sum() if g[col].sum()>EPS else np.nan
                if key[0]=='Edge' and 'mixed_pair_n' in g:
                    t['pair_mass']=v.mixed_pair_n.sum()/(g.DDoS_ICMP.sum()+g.DDoS_UDP.sum())
                result.append(t)
    return pd.DataFrame(result)


def report(snapshot,out):
    data=json.loads(gzip.decompress(snapshot.read_bytes()))
    info=json.loads((out/'checks.json').read_text(encoding='utf8'))
    assert sha(snapshot)==info['source_sha256']
    f=pd.read_csv(out/'folds.csv')
    c=pd.read_csv(out/'candidates.csv')
    paths=rank_movements(f,c)
    assert len(paths)==info['done']['prefixes']
    leaves,counts=read_audit(snapshot.parent,out,data,paths)
    n=paths.groupby(CELL).agg(n=('fold','size'),flagged=('guard_trigger','sum'),changed=('guard_changed','sum'),
       same_joint=('guard_joint','sum'),review_joint=('review_joint','sum'),
       median_before=('joint_rank_B','median'),median_after=('joint_rank_guard','median'),
       orig_raw=('orig_B','mean'),guard_raw=('guard_B','mean'),guard_joint=('guard_J','mean'),
       alt_raw=('joint_B','mean'),alt_joint=('joint_J','mean'),
       held_joint_guard=('guard_outer_joint','mean'),held_joint_alt=('joint_outer_joint','mean'),
       guard_near=('guard_near','sum'),orig_near=('orig_near','sum')).reset_index()
    byfield=paths.groupby(CELL+['guard']).agg(n=('fold','size'),raw=('guard_B','mean'),
        exact=('guard_J','mean'),test_exact=('guard_outer_joint','mean'),alternative=('joint_B','mean'),
        test_alt=('joint_outer_joint','mean'),xfit_e=('guard_e','mean'),xfit_e0=('guard_e0','mean'),
        residual=('guard_r','mean'),target_rank=('joint_rank_guard','median'),
        exact_zero=('guard_joint_zero','sum'),near=('guard_near','sum'),
        u=('guard_u','mean'),vs_gb=('guard_vs_gb','mean'),d=('guard_d','mean'),
        error=('guard_pair','mean'),joint_error=('joint_pair','mean')).reset_index()
    compare=f.pivot(index=KEY,columns='method',values='field').reset_index()
    identity=[]
    for key,v in compare.groupby(CELL):
        for method in ('GB','GB_copy','GB_res','GB_min','GB_in','GB_strict','GB_loose','GB_zero',
                       'GB_weak','GB_review','joint','KM_guard','Tree_guard'):
            identity.append(dict(zip(CELL,key),method=method,same=int(v[method].eq(v.GB_guard).sum()),
                                 n=len(v)))
    tabs=dict(ranking=paths,rank_summary=n,guard_fields=byfield,agreement=pd.DataFrame(identity),
              leaf_groups=leaves,leaf_summary=stop_groups(leaves,paths))
    for k,v in tabs.items():
        v.to_csv(out/(k+'.csv'),index=False)
    report=dict(sha256=sha(Path(__file__)),audit_sha256=sha(snapshot.parent/'audit_c1.json'),
            audit_code=sha(ROOT/'scripts/c1_audit.py'),counts=counts,rows={k:len(t) for k,t in tabs.items()})
    (out/'mechanism.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(report)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('snapshot',type=Path)
    ap.add_argument('out',type=Path)
    args=ap.parse_args()
    report(args.snapshot,args.out)

