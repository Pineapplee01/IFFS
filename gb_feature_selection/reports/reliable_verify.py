"""Reconstruct all primary outcomes and the paired explanation summaries from exports."""
import ast
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd


def report(out):
    ref = Path(__file__).resolve().parents[1]/'verified'/'holdout_20270101_212325'
    prior = pd.read_csv(ref/'results.csv')
    regs = {ds:json.loads((ref/f'{ds}.json').read_text()) for ds in ('Edge','X')}
    records,balls,diagnostic = [],[],[]
    for folder in sorted((out/'runs').glob('*_*_*')):
        ds,seed,task = folder.name.split('_')
        meta = regs[ds]['splits'][seed]
        source = json.loads((folder/'locked.json').read_text())
        assert source['split']==meta['sha256'] and len(source['plan'])==13
        old = prior[(prior.dataset==ds)&(prior.seed==int(seed))&(prior.task==task)]
        for item in source['plan']:
            k,m = item['k'],item['method']
            r = json.loads((folder/f'{m}_{k}.json').read_text())
            assert r['fields']==item['fields'] and r['cols']==item['cols']
            assert (r['ds'],r['seed'],r['task'],r['k'],r['method'])==(ds,int(seed),task,k,m)
            assert abs(max(r['validation'])-r['val'])<1e-10
            assert (r['depth'] is None)==(r['validation'][1]>r['validation'][0])
            cm = np.asarray(r['cm'])
            test = meta['counts'][2]
            if task=='binary':
                test = [test[0],sum(test[1:])]
            assert cm.sum(1).tolist()==test
            f1 = np.mean(2*cm.diagonal()/(cm.sum(0)+cm.sum(1)))
            assert abs(f1-r['f1'])<1e-10
            def baseline(name):
                return old[(old.method==name)&(old.k==k)].iloc[0]
            p1 = baseline('P1-BIC')
            control = baseline('CMIM')
            assert item['fields'][:-1]==ast.literal_eval(control.fields)[:-1]
            if m=='P1':
                assert abs(p1.macro_f1-f1)<1e-10 and cm.tolist()==ast.literal_eval(p1.cm)
            row = dict(dataset=ds,task=task,seed=int(seed),k=k,method=m,field=item['fields'][-1],
                f1=100*f1,accuracy=100*r['accuracy'],balanced=100*r['balanced'],mcc=r['mcc'],
                validation=100*r['val'],p1=100*p1.macro_f1,cmim=100*control.macro_f1,
                delta=100*(f1-p1.macro_f1),vs_cmim=100*(f1-control.macro_f1),
                balls=item['balls'],merged=item['merged'],score=item['score'],raw=item['raw'],
                ties=item['ties'],fallback=item['fallback'],cached=r['prior'] and k!=5)
            if k==5:
                info = r['explain']
                n = item['balls']
                assert sum(item['support'])==meta['sizes'][0]
                assert sum(info['test_counts'])==cm.sum()
                w = np.asarray(item['weights'])
                h = np.asarray(info['test_bits'])
                assert len(w)==len(h)==n and abs(w.sum()-item['score'])<1e-8
                top = int(w.argmax())
                assert top==info['top']
                valid = w.sum()>1e-10 and h.sum()>1e-10 and n>1
                tv = .5*abs(w/w.sum()-h/h.sum()).sum() if valid else None
                if valid:
                    assert abs(tv-info['tv'])<1e-9
                losses = np.asarray(info['loss'])
                if len(losses):
                    assert losses.shape==(5,3) and info['matched_rows']>=32
                    high,low,rnd = losses.mean(0)
                    row.update(high=high,low=low,random=rnd,gap=high-low,vs_random=high-rnd)
                row.update(tv=tv,top_recovered=info['recovered'],empty=info['empty'],
                           matched=info['matched_rows'],top=top,top_support=info['top_train'])
                for j in range(n):
                    balls.append(dict(dataset=ds,seed=seed,task=task,method=m,ball=j,field=row['field'],
                       train=item['support'][j],test=info['test_counts'][j],empirical=item['plug_in'][j],
                       weight=w[j],test_bits=h[j],direction1=item['directions'][0][j],
                       direction2=item['directions'][1][j],effective=item.get('effective_groups',[None]*n)[j]))
                for field,scores in item['rivals'].items():
                    diagnostic.append(dict(dataset=ds,task=task,seed=seed,method=m,field=field,
                                          empirical=scores[0],corrected=scores[1]))
            records.append(row)
    df = pd.DataFrame(records)
    assert len(df)==260 and not df.duplicated(['dataset','task','seed','k','method']).any()
    keys = ['dataset','task','method']
    assert df.groupby(keys+['k']).size().eq(5).all()
    extra = []
    for f in sorted((out/'extended').glob('*/Stop_*.json')):
        d = json.loads(f.read_text())
        ds,s,t = f.parent.name.split('_')
        k = d['k']
        r = df[(df.dataset==ds)&(df.seed==int(s))&(df.task==t)&
               (df.k==k)&(df.method=='Reliable')].iloc[0]
        assert d['balls']==r.balls and k!=5
        src = json.loads((out/'runs'/f.parent.name/f'Reliable_{k}.json').read_text())
        assert d['fields'][:-1]==src['fields'][:-1]
        if d['reuse']=='Reliable':
            assert d['fields']==src['fields']
        else:
            src = d
        cm = np.array(src['cm'])
        counts = regs[ds]['splits'][s]['counts'][2]
        assert cm.sum(1).tolist()==(counts if t=='multiclass' else [counts[0],sum(counts[1:])])
        f1 = float(np.mean(2*cm.diagonal()/(cm.sum(0)+cm.sum(1))))
        assert abs(f1-src['f1'])<1e-10 and abs(src['val']-max(src['validation']))<1e-10
        extra.append(dict(dataset=ds,task=t,seed=int(s),k=k,method='Stop',field=d['fields'][-1],
                   f1=100*f1,validation=100*src['val'],p1=r.p1,cmim=r.cmim,delta=100*f1-r.p1,
                   vs_cmim=100*f1-r.cmim,balls=r.balls,merged=r.merged,score=d['raw'],
                   raw=d['raw'],cached=d['reuse']!='new'))
    assert len(extra)==80
    df = pd.concat([df,pd.DataFrame(extra)],ignore_index=True)
    assert not df.duplicated(keys+['seed','k']).any() and df.groupby(keys+['k']).size().eq(5).all()
    df.to_csv(out/'paired.csv',index=False)
    pd.DataFrame(balls).to_csv(out/'balls.csv',index=False)
    pd.DataFrame(diagnostic).to_csv(out/'candidate_scores.csv',index=False)
    pairs = pd.read_csv(out/'pair.csv')
    assert len(pairs)==200 and pairs.groupby(keys).size().eq(10).all()
    stability = pairs.groupby(keys)[['ari','rho','jaccard','same_field']].mean()
    stability['rho_n'] = pairs.groupby(keys).rho.count()
    primary = df[df.k==5].groupby(keys)
    agg = primary[['f1','accuracy','delta','vs_cmim','balls','merged','tv','top_recovered',
                   'high','low','random','gap','vs_random','matched']].mean()
    agg['std'] = primary.f1.std()
    agg['eligible'] = primary.gap.count()
    agg['positive'] = primary.gap.apply(lambda x:int((x>0).sum()))
    agg['tv_n'] = primary.tv.count()
    agg.join(stability).to_csv(out/'primary_summary.csv')
    df.groupby(keys+['k'])[['f1','delta','vs_cmim','balls']].mean().to_csv(out/'by_budget.csv')


if __name__=='__main__':
    report(Path(sys.argv[1]))
