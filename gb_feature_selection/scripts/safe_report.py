"""Summarize paired results using seeds as descriptive units. No sample exports."""
import json,hashlib,itertools,platform
import numpy as np
import pandas as pd
from scripts.safe_registry import OUT,SEEDS
from scripts.safe_eval import MODES
from scripts.industrial_cv3 import BUDGETS
from data_io import file_hash


def report():
    import xgboost,sklearn
    rows=[];audits=[];traces=[];locks=[];per=[];checks={}
    for ds in ['X','Edge']:
        root=OUT/ds
        reg=json.loads((root/'registry.json').read_text())
        labels=reg['labels']
        g,y=[np.load(root/(n+'.npy')) for n in ['groups','y']]
        assert reg['n']==len(g)==len(y)
        for seed in SEEDS:
            coverage=np.zeros(len(g),dtype=int)
            for f in range(4):
                key=f'{seed}_{f}'
                split=np.load(root/(key+'.npy'))
                mapping=np.empty(g.max()+1,dtype=np.int8)
                mapping[g]=split
                assert np.array_equal(mapping[g],split)
                if f:coverage+=split==2
                counts=np.array(reg['splits'][key]['counts'])
                assert counts.min()>0 and np.array_equal(counts,np.bincount(split*len(labels)+y).reshape(counts.shape))
                info=dict(ds=ds,protocol='cv3' if f else 'holdout',seed=seed,fold=f)
                for i,p in enumerate(['train','valid','test']):
                    audits.append(dict(**info,partition=p,n=int((split==i).sum()),groups=len(np.unique(g[split==i])),
                        min_support=counts[i].min(),sha256=file_hash(root/(key+'.npy')),**dict(zip(labels,counts[i]))))
                lockfile=root/(key+'_lock.json')
                lock=json.loads(lockfile.read_text())
                assert lock['winner']==max(['V5','geometry'],key=lambda m:lock[m]['rf_validation'])
                for m in MODES:
                    locks.append(dict(**info,mode=m,winner=lock['winner'],**lock[m]))
                r=json.loads((root/(key+'_ranks.json')).read_text())['refit' if f else 'train']
                assert set(r['names'])<=set(reg['names'])
                for m,v in r['ranks'].items():
                    for step,(j,t) in enumerate(zip(v['order'],v['trace']),1):
                        traces.append(dict(**info,mode=m,step=step,field=r['names'][j],groups=t[0],score=t[1],ties=t[2],
                                           rank_seconds=v['seconds']))
                for model in ['RF','MLP','XGB']:
                    file=root/f'{key}_{model}.json'
                    assert file.stat().st_mtime_ns>=lockfile.stat().st_mtime_ns
                    batch=json.loads(file.read_text())
                    assert len(batch)==(21 if model=='RF' else 5)
                    for res in batch:
                        m,k=res['mode'],res['k']
                        fields=res.pop('fields')
                        assert set(fields)==(set(r['names']) if m=='all' else {r['names'][j] for j in r['ranks'][m]['order'][:k]})
                        assert m=='all' or len(set(fields))==k
                        assert res['ds']==ds and res['key']==key and res['model']==model
                        recall=res.pop('recall')
                        assert np.isclose(np.mean(recall),res['balanced_accuracy'])
                        assert np.isclose(1-recall[0],res['normal_far'])
                        row={**info,**res,'k':str(k),'fields':'|'.join(fields)}
                        rows.append(row)
                        if m==lock['winner'] and k==5:
                            rows.append({**row,'mode':'valid_GB'})
                        for c,rec in enumerate(recall):
                            per.append(dict(**info,model=model,mode=m,k=k,label=labels[c],support=counts[2,c],recall=rec))
            assert np.all(coverage==1)
        checks[ds]=dict(sha256=reg['sha256'],groups=reg['groups'],columns=reg['names'],rows=reg['n'])
    s=pd.DataFrame(rows)
    assert len(s)==1360 and not s.duplicated(['ds','protocol','seed','fold','model','mode','k']).any()
    keys=['ds','protocol','model','mode','k']
    metrics=['macro_f1','balanced_accuracy','normal_far','rare_attack_macro_recall','worst_recall','fit_seconds','predict_seconds']
    out=OUT/'report'
    out.mkdir(exist_ok=True)
    extra=pd.read_csv(OUT/'controls.csv')
    assert len(extra)==25 and extra.groupby(['ds','method']).seed.nunique().eq(5).all()
    extra.to_csv(out/'controls.csv',index=False)
    collision=pd.read_csv(OUT/'collisions.csv')
    assert len(collision)==110
    collision.to_csv(out/'collisions.csv',index=False)
    checks['transformed_full_vector_matches']=int(collision.matches.sum())
    chosen=[]
    for seed in SEEDS:
        for ds in ['X','Edge']:
            info=json.loads((OUT/ds/f'{seed}_0_knn_lock.json').read_text())
            assert info['k']==int(max(info['validation'],key=info['validation'].get))
            for k,v in info['validation'].items():
                chosen.append(dict(ds=ds,seed=seed,k=k,validation_f1=v,selected=int(k)==info['k']))
    pd.DataFrame(chosen).to_csv(out/'mi_validation.csv',index=False)
    for table,name in [(s,'scores'),(per,'classes'),(locks,'locks'),(traces,'traces'),(audits,'splits')]:
        pd.DataFrame(table).to_csv(out/(name+'.csv'),index=False)
    seeds=s.groupby(keys+['seed'])[metrics].mean().reset_index()
    seeds.to_csv(out/'seeds.csv',index=False)
    summary=seeds.groupby(keys)[metrics].mean()
    summary['sd']=seeds.groupby(keys).macro_f1.std()
    stability={}
    for index,block in s.groupby(keys):
        sets=[set(x.split('|')) for x in block.fields]
        stability[index]=np.mean([len(a&b)/len(a|b) for a,b in itertools.combinations(sets,2)])
    summary['jaccard']=[stability[t] for t in summary.index]
    summary.to_csv(out/'summary.csv')
    table=seeds[seeds.k!='all'].pivot(index=['ds','protocol','model','k','seed'],columns='mode',values='macro_f1')
    pairs=[]
    for idx,sub in table.groupby(level=[0,1,2,3]):
        for m,b in itertools.product(['geometry','V5','valid_GB'],['MI','CMIM']):
            if sub[m].isna().any():continue
            d=(sub[m]-sub[b])*100
            pairs.append([*idx,m,b,d.mean(),d.min(),d.max(),int((d>1e-8).sum()),int((d.abs()<=1e-8).sum()),int((d< -1e-8).sum())])
    pd.DataFrame(pairs,columns='ds protocol model k mode baseline mean_pp min_pp max_pp win tie loss'.split()).to_csv(out/'paired.csv',index=False)
    checks.update(python=platform.python_version(),sklearn=sklearn.__version__,xgboost=xgboost.__version__,numpy=np.__version__,
        pandas=pd.__version__,scores=1240,derived=120,run=OUT.name,hashes={p.name:file_hash(p) for p in out.glob('*.csv')},
        source={p.name:file_hash(p) for p in sorted((OUT.parent.parent/'scripts').glob('safe_*')) if p.is_file()})
    (out/'checks.json').write_text(json.dumps(checks,indent=2))
    print('verified',out,flush=True)

if __name__=='__main__':report()
