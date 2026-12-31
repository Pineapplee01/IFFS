"""Verify natural selectors and generate paired comparisons, without mixing budgets."""
from pathlib import Path
import os, json
import numpy as np
import pandas as pd
from scripts.natural_pair import BASE,OUT,save,jobs,TARGETS,MODES,context
from data_io import file_hash

def compile_results():
    folder=OUT/'report'
    folder.mkdir(exist_ok=True)
    results=[];timing=[];cases=[];details=[]
    for ds,s,f in jobs():
        key,p,sha,tr,te,y,r,z=context(ds,s,f)
        labels=json.loads((p/'registry.json').read_text())['labels']
        names=r['names']
        prefix=f'{ds}_{key}_'
        meta=dict(ds=ds,seed=s,fold=f,sha=sha,available=len(names),train=len(tr),test=len(te))
        def read(mode):
            x=json.loads((OUT/(prefix+mode+'.json')).read_text())
            assert x['sha']==sha
            return x
        own=read('matched')['rows']
        for m in MODES:
            info=read('rank_'+m)
            assert info['order'][:12]==r['ranks'][m]['order']
            for step in (5,8,12):
                timing.append(dict(**meta,mode=m,k=step,seconds=info['history'][step-1][3]))
            for k,v in info['details'].items():
                k=int(k)
                assert abs(info['history'][k-1][1]-v['bits'])<1e-8
                counts=np.array(v.pop('class_counts'))
                assert counts.sum()==v['top_support']
                top=sorted(np.flatnonzero(counts),key=lambda i:-counts[i])[:3]
                cases.append(dict(**meta,mode=m,k=k,**v,
                      classes='|'.join(f'{labels[i]}={counts[i]}' for i in top)))
        for m in TARGETS:
            actual=read(m)
            k=actual['k']
            assert len(set(actual['fields']))==k and set(actual['fields'])<=set(names)
            trace=actual['trace']
            if m=='SFS':
                assert len(trace)==len(names) and len(set(t['field'] for t in trace))==len(names)
                assert [names[t['field']] for t in trace if t['accepted']]==actual['fields']
                for t in trace:
                    assert t['accepted']==(t['before'] is None or t['value']>.96*t['before'])
                    details.append(dict(**meta,target=m,**{**t,'field':names[t['field']]}))
            elif m=='GBNRS':
                remain=names.copy()
                for t in trace[1:]:
                    if t['remove']:
                        assert t['mean_purity']>=.95 and t['rebuild']['pure']>0
                        remain.remove(names[t['field']])
                    details.append(dict(**meta,target=m,**{**t,'field':names[t['field']]}))
                assert remain==actual['fields'] and (k==1 or len(trace)==len(names)+1)
            else:
                assert len(trace['remaining'])>=k
                assert trace['remaining'][-1]==0 or len(trace['remaining'])==len(names)
                details.append(dict(**meta,target=m,**trace))
            comparable=[x for x in own if x['k']==k]
            assert sorted(t['method'] for t in comparable)==sorted(MODES)
            for item in [actual]+comparable:
                assert item['k']==len(set(item['fields']))==k
                assert all(0<=item[v]<=1 for v in ['macro_f1','normal_far','rare_attack_macro_recall'])
                if set(item['fields'])==set(actual['fields']):
                    assert abs(item['macro_f1']-actual['macro_f1'])<1e-8
                results.append(dict(**meta,target=m,mode=item['method'],k=k,
                        fields='|'.join(item['fields']),selection_seconds=item['seconds'],
                        macro_f1=item['macro_f1'],normal_far=item['normal_far'],
                        rare_recall=item['rare_attack_macro_recall'],attack_recall=item['attack_recall'],
                        delta_pp=100*(item['macro_f1']-actual['macro_f1'])))
    df=pd.DataFrame(results)
    assert len(df)==450
    keys=['ds','target','mode']
    per=df.groupby(keys+['seed'])[['macro_f1','normal_far','rare_recall','attack_recall','delta_pp','k']].mean().reset_index()
    summary=per.groupby(keys)[['k','macro_f1','normal_far','rare_recall','attack_recall','delta_pp']].mean()
    summary['sd']=per.groupby(keys).macro_f1.std()
    summary['wins']=per.groupby(keys).delta_pp.apply(lambda v:(v>1e-7).sum())
    summary['ties']=per.groupby(keys).delta_pp.apply(lambda v:(v.abs()<=1e-7).sum())
    summary['seconds_median']=df.groupby(keys).selection_seconds.median()
    summary['min_k']=df.groupby(keys).k.min()
    summary['max_k']=df.groupby(keys).k.max()
    for data,title in [(df,'folds'),(per,'seeds'),(summary.reset_index(),'comparison'),(cases,'explanations'),(timing,'times'),(details,'decisions')]:
        pd.DataFrame(data).to_csv(folder/(title+'.csv'),index=False)
    assert len(cases)==180 and len(timing)==360
    import shutil
    shutil.copyfile(OUT/'cases.json',folder/'cases.json')
    base=BASE/'report'
    fixed=pd.read_csv(base/'summary.csv',dtype={'k':str})
    fixed[(fixed.protocol=='cv3') & fixed.k.isin(['5','8','all'])].to_csv(folder/'fixed.csv',index=False)
    save(folder/'audit.json',dict(source=BASE.name,run=OUT.name,folds=30,selectors=90,pairs=360,
         files={p.name:file_hash(p) for p in folder.iterdir() if p.suffix in ('.csv','.json') and p.name!='audit.json'},
         scripts={p.name:file_hash(p) for p in Path('scripts').glob('*.py') if p.stem.startswith(('natural','full_','safe_rank','gb_matched'))},
         upstream={'GBDH':file_hash(Path('runs/fullref_src/GBDH.txt')),'SFS':file_hash(Path('../references/SFS-GBC/MAIN'))}))
    print(summary.round(4).to_string())

if __name__=='__main__':compile_results()
