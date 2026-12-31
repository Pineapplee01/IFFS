"""Fail closed on mixed cohorts, missing folds, inconsistent scores or controls."""
import json
import numpy as np
import pandas as pd
from scripts.full_cv3 import OUT, METHODS, SOURCES, BUDGETS
from data_io import file_hash


def audit():
    report = OUT/'report'
    s,c,t,a = [pd.read_csv(report/(k+'.csv')) for k in ['scores','classes','trace','audit']]
    assert len(a)==6 and len(s)==954 and len(t)==1500
    assert a.overlap.eq(0).all() and a.min_support.gt(0).all()
    assert t.score.ge(-1e-10).all() and (t.score<=t.residual_bits+1e-10).all()
    assert t.ties.between(1,t.candidates).all()
    assert not t.duplicated(['dataset','scale','method','fold','step']).any()
    stats = []
    for ds,(_,n,nc,digest) in SOURCES.items():
        root = OUT/ds
        card = json.loads((report/(ds+'.json')).read_text())
        assert card['sha256']==digest and card['rows']==n
        y,g,idx = [np.load(root/(k+'.npy')) for k in ['y','g','fold']]
        assert np.array_equal(idx,np.load(report/(ds+'_fold.npy')))
        assert len(idx)==n and set(idx)=={1,2,3}
        assert card['labels'][0]=='Normal' and len(card['labels'])==nc
        for i in range(1,4):
            held = idx==i
            assert not np.intersect1d(g[held],g[~held]).size
            counts = np.bincount(y[held],minlength=nc)
            assert counts.min()>0
            assert a.query('dataset==@ds and fold==@i').heldout.item()==held.sum()
            scores = s.query('dataset==@ds and fold==@i')
            ref = scores.query("method=='CMIM' and k==5").fields.item().split('|')[:4]
            for mode,methods in zip(['minmax','robust'],METHODS):
                block = scores[scores.scale==mode]
                assert set(block.method)==set(methods)
                for m,rows in block.groupby('method'):
                    ks = [len(card['fields'])] if m=='all' else ([5] if m.startswith('fixed_') else list(BUDGETS))
                    assert sorted(rows.k)==ks
                    order = rows.sort_values('k').fields.iloc[-1].split('|')
                    assert len(set(order))==len(order) and set(order)<=set(card['fields'])
                    if m.startswith('fixed_'):
                        assert order[:4]==ref
                    for r in rows.itertuples():
                        assert r.fields.split('|')==order[:r.k] and r.k<=len(order)
                    pc = c.query('dataset==@ds and fold==@i and scale==@mode and method==@m').sort_values('class_id')
                    assert list(pc.label)==card['labels'] and np.array_equal(pc.support,counts)
                    assert np.allclose(pc.correct/pc.support,pc.recall)
                    assert np.isclose(1-pc.recall.iloc[0],rows[rows.k==(5 if m!='all' else ks[0])].normal_far.item())
            for _,sub in scores.groupby(scores.fields.map(lambda x:tuple(sorted(x.split('|'))))):
                assert sub.macro_f1.nunique()==1
        stats.append(dict(dataset=ds,rows=n,classes=nc,fold_sha256=file_hash(root/'fold.npy')))
    assert s[['macro_f1','normal_far','attack_recall','rare_attack_macro_recall']].apply(lambda v:v.between(0,1)).all().all()
    print('PASS',stats,len(s),'results,',len(t),'trace rows')
    (report/'checks.json').write_text(json.dumps(dict(datasets=stats,scores=len(s),trace=len(t),
           hashes={p.name:file_hash(p) for p in report.glob('*.csv')}),indent=2))


if __name__=='__main__':
    audit()
