"""Post-selection summaries: endpoint stops, field attributions, and matched comparisons."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

from reports.ball_generation_report import ROOT,KEY,CELL,PRIMARY,check,read,sha,digest,EPS

GROUPS=['size','depth','bic','rejected','indivisible','no_axis','no_valid']


def terminals(source,out,snapshot):
    data=read(source.parent/'terminal.json.gz')
    assert data['script']==sha(ROOT/'scripts/g1_terminal.py')
    assert data['frozen']==digest(snapshot['frozen.json'])
    assert set(data['records'])==set(snapshot['folders'])
    summary=[];detail=[];scores=[];example=[]
    for base,cases in data['records'].items():
        ent=snapshot['folders'][base]
        r=ent['choices']
        meta={k:r[k] for k in KEY if k!='k'}
        for k,blob in cases.items():
            case=r['cases'][k]
            picks={a:case['methods'][a]['field'] for a in PRIMARY}
            for stage,rows in [('stop',blob['rows']),('leaf',blob['local'])]:
                for s in rows:
                    head=dict(**meta,k=int(k),stage=s['stage'],reason=s['reason'])
                    head.update({name:s[name] for name in ('mass','loss','h','exact','DDoS_ICMP','DDoS_UDP','mix_pair') if name in s})
                    fields=[n[2:] for n in s if n.startswith('B/')]
                    if stage=='stop':
                        summary.append(dict(head,refined=s['refined'],leaves=s['leaves']))
                    else:
                        head.update({name:s[name] for name in ('leaf','path','depth','count','source','parent')})
                        detail.append(head)
                    for name in fields:
                        B=s['B/'+name];J=s['J/'+name]
                        q=dict(head,field=name,B=B,J=J,excess=B-J,
                               **{'pick_'+z:int(name==picks[z]) for z in picks})
                        if stage=='stop':
                            scores.append(dict(q,refined=s['refined']))
                        else:
                            example.append(q)
    t={k:pd.DataFrame(v) for k,v in zip(['terminal','terminal_fields','edge_leaves','edge_leaf_fields'],
                                       [summary,scores,detail,example])}
    keys=KEY+['stage']
    z=t['terminal'].groupby(keys)[['mass','loss','h','exact','leaves']].sum().reset_index()
    parts=pd.read_csv(out/'ranks.csv').set_index(KEY)
    cand=pd.read_csv(out/'candidates.csv').set_index(KEY+['field'])
    total=t['terminal_fields'].groupby(keys+['field'])[['B','J']].sum().reset_index()
    for name,pre in [('fit','train'),('test','test')]:
        e=z[z.stage==name].set_index(KEY)
        kind=parts.reindex(e.index)
        check(e.mass,1)
        check(e.loss,kind[pre+'_lost_new'])
        check(e.leaves,kind.new_leaves)
        graph=total[total.stage==name].set_index(KEY+['field'])
        a=cand.reindex(graph.index)
        check(graph.B,a['G1' if name=='fit' else 'test_G1'])
        if name=='fit':
            check(graph.J,a.joint)
    for name,q in [('terminal','edge_leaves'),('terminal_fields','edge_leaf_fields')]:
        i=keys+['reason']+(['field'] if 'fields' in q else [])
        cols=(['B','J','excess'] if 'fields' in q else ['mass','h','loss','mix_pair'])
        expected=t[name].query("ds=='Edge' and k==8 and p in (1,3)").groupby(i)[cols].sum()
        observed=t[q].groupby(i)[cols].sum()
        assert expected.index.equals(observed.index)
        check(expected,observed)
    cols=['mass','loss','h','exact','DDoS_ICMP','DDoS_UDP','mix_pair','leaves']
    grp=t['terminal'].groupby(CELL+['stage','reason'])[cols].sum()
    den=t['terminal'].drop_duplicates(keys).groupby(CELL+['stage']).size()
    for name in ['mass','loss','h','exact']:
        grp[name]=grp[name]/den
    per=grp.groupby(level=CELL+['stage'])
    grp['loss_share']=grp.loss/per.loss.transform('sum')
    grp['pair_mass']=grp.mix_pair/(per.DDoS_ICMP.transform('sum')+per.DDoS_UDP.transform('sum'))
    t['terminal_summary']=grp.reset_index()
    return t


def edge(t,out):
    r=pd.read_csv(out/'ranks.csv')
    c=pd.read_csv(out/'candidates.csv')
    a=r.query("ds=='Edge' and k==8").copy()
    q=c.query("ds=='Edge' and k==8").copy()
    q=q.merge(a[KEY+['GB','G1','GB_guard','G1_guard','joint','GB_http','G1_http','G1_icmp_udp','G1_tcp']],
              on=KEY,suffixes=('','_pick'),validate='many_to_one')
    q['initial_http']=q.GB_http.astype(int)
    q['new_kind']=np.select([q.G1_http==1,q.G1_icmp_udp==1,q.G1_tcp==1],
                             ['HTTP','ICMP/UDP','TCP'],default='other')
    frames=[]
    for role in ['GB','G1','joint','GB_guard','G1_guard','tcp']:
        name=q[role+'_pick'] if role!='tcp' else 'tcp.checksum'
        rows=q[q.field==name].copy()
        rows['role']=role
        frames.append(rows)
    q=pd.concat(frames,ignore_index=True)
    q['delta']=q.G1-q.GB
    q['test_delta']=q.test_G1-q.test_GB
    q['excess_before']=q.GB-q.joint
    q['excess_after']=q.G1-q.joint
    t['edge_fields']=q
    cols=['GB','G1','joint','GB_rank','G1_rank','test_GB','test_G1','delta','test_delta',
          'excess_before','excess_after']
    sel=q[q.initial_http==1]
    group=[]
    for label,sub in [('all',q),('original_http',sel),('kept_http',sel[sel.new_kind=='HTTP']),
                      ('tcp_after',q[q.new_kind=='TCP']),('target_after',q[q.new_kind=='ICMP/UDP'])]:
        z=sub.groupby(['p','role'])
        b=z[cols].mean()
        b['n']=z.size()
        b['subset']=label
        group.append(b.reset_index())
    t['edge_field_summary']=pd.concat(group,ignore_index=True)
    term=t['terminal_fields'].query("ds=='Edge' and k==8")
    ids=KEY+['stage','reason','field']
    term=term.groupby(ids)[['B','J','excess']].sum().reset_index()
    v=q[KEY+['role','field','initial_http','new_kind']].merge(term,on=KEY+['field'])
    subset=[]
    for label,part in [('all',v),('original_http',v[v.initial_http==1])]:
        keys=['p','stage','role']
        denom=part.drop_duplicates(keys+['seed','fold']).groupby(keys).size()
        sums=part.groupby(keys+['reason'])[['B','J','excess']].sum().div(denom,axis=0)
        sums['subset']=label
        subset.append(sums.reset_index())
    t['edge_by_stop']=pd.concat(subset,ignore_index=True)
    trace=a[a.p==1].merge(a[a.p==3],on=['ds','k','seed','fold'],suffixes=('_1','_3'),validate='one_to_one')
    keep=['ds','seed','fold','k']
    for p in ('1','3'):
        keep+=[col+'_'+p for col in ['prefix','GB','G1','joint','GB_http','G1_http','G1_vs_gb',
                         'G1_pair','test_accepted_mass','train_lost_new','test_lost_new','joint_rank_G1']]
    z=trace[keep].copy()
    z['same_order']=z.prefix_1==z.prefix_3
    z['overlap']=[len(set(a.split('|'))&set(b.split('|'))) for a,b in zip(z.prefix_1,z.prefix_3)]
    t['scale_pairs']=z

def guards(t,out):
    f=pd.read_csv(out/'folds.csv')
    r=pd.read_csv(out/'ranks.csv')
    z=f[f.method.isin(['G1','GB','G1_guard','G1_review','joint'])].set_index(KEY+['method'])
    res=[]
    for (ds,p,k),group in r.groupby(CELL):
        for seed,b in group.groupby('seed'):
            for row in b.itertuples(index=False):
                key=(row.ds,row.seed,row.fold,row.p,row.k)
                old=z.loc[key+('GB',)]
                new=z.loc[key+('G1',)]
                j=z.loc[key+('joint',)]
                res.append(dict(ds=ds,p=p,k=k,seed=seed,fold=row.fold,changed=int(old.field!=new.field),
                        old=old.field,new=new.field,joint=j.field,
                        f1_delta=new.vs_gb,new_d=new.d,old_d=old.d,new_u=new.u,old_u=old.u,
                        gained=int(new.vs_gb>EPS),lost=int(new.vs_gb<-EPS),
                        extra_leaves=row.added,entropy_drop=row.loss_drop,
                        far=new.far_vs_gb,rare=new.rare_vs_gb))
    t['changes']=pd.DataFrame(res)
    total=t['changes'].groupby(CELL)
    stats=total.agg(n=('fold','size'),switch=('changed','sum'),wins=('gained','sum'),losses=('lost','sum'),
                    delta=('f1_delta','mean'),worst=('f1_delta','min'),best=('f1_delta','max'),
                    old_d=('old_d','mean'),new_d=('new_d','mean'),new_u=('new_u','mean'),
                    old_u=('old_u','mean'),rare=('rare','mean'),far=('far','mean')).reset_index()
    t['protection']=stats
    a=pd.read_csv(out/'classes.csv')
    role=a[a.method=='G1'].merge(f[f.method=='G1'][KEY+['gb_field','field','match_gb']],on=KEY)
    role=role[role.match_gb==0]
    sums=role.groupby(CELL+['label'])[['contribution_vs_gb','f1_vs_gb','recall_vs_gb']].sum()
    t['class_changes']=sums.div(total.size(),axis=0).reset_index()
    t['changed_classes']=role[KEY+['gb_field','field','label','n','f1','f1_vs_gb','contribution_vs_gb','recall_vs_gb']]


def build(source,out):
    snapshot=read(source)
    assert sha(source)==json.loads((out/'checks.json').read_text(encoding='utf8'))['source_sha256']
    t=terminals(source,out,snapshot)
    edge(t,out)
    guards(t,out)
    for name,v in t.items():
        v.to_csv(out/(name+'.csv'),index=False)
    checks=dict(script=sha(Path(__file__)),terminal=sha(source.parent/'terminal.json.gz'),
                terminal_code=sha(ROOT/'scripts/g1_terminal.py'),rows={name:len(v) for name,v in t.items()})
    (out/'terminal_checks.json').write_text(json.dumps(checks,indent=2),encoding='utf8')
    print('Terminal and field diagnostics',checks['rows'])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('source',type=Path)
    parser.add_argument('out',type=Path)
    a=parser.parse_args()
    build(a.source,a.out)

