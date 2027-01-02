"""Independent artifact checks for the two-cohort CV3 protocol."""
from pathlib import Path
import json
import argparse
import pandas as pd
import numpy as np


def audit(root):
    meta = json.loads((root/'meta.json').read_text(encoding='utf8'))
    s,a,p,t,c = [pd.read_csv(root/(f+'.csv')) for f in ['scores','audit','splits','trace','classes']]
    assert len(a)==6 and a.overlap.eq(0).all() and a.min_support.gt(0).all()
    methods = 14 if meta.get('geometry')=='robust' else 19
    assert len(s)==6*(methods*5+4+1) and s.macro_f1.between(0,1).all()
    assert not s.duplicated(['dataset','fold','method','k']).any()
    assert not t.duplicated(['dataset','fold','method','step']).any()
    assert (t.score<=t.residual_bits+1e-10).all()
    assert t.ties.between(1,t.candidates).all()
    assert t.loc[t.residual_bits<1e-12,'score'].le(1e-12).all()
    assert len(t)==6*(11*11+4)
    for r in a.itertuples():
        card = meta[r.dataset]
        samples = p[p.dataset==r.dataset]
        assert sorted(samples.sample_index)==list(range(card['rows']))
        assert samples.fold.eq(r.fold).sum()==r.heldout==card['rows']-r.train
        sf = s[(s.dataset==r.dataset)&(s.fold==r.fold)]
        prefix = sf[(sf.method=='CMIM')&(sf.k==5)].fields.item().split('|')[:4]
        for m,sub in sf.groupby('method'):
            seq = sub.sort_values('k').fields.iloc[-1].split('|')
            assert len(seq)==len(set(seq)) and set(seq)<=set(card['features'])
            if m.startswith('fixed_'):
                assert seq[:4]==prefix
            for row in sub.itertuples():
                assert row.fields.split('|')==seq[:row.k] and len(seq)>=row.k
        z = c[(c.dataset==r.dataset)&(c.fold==r.fold)]
        assert z.groupby('method').support.sum().eq(r.heldout).all()
        assert z.groupby('label').support.nunique().eq(1).all()
        assert z.groupby('method').label.nunique().eq(len(card['labels'])).all()
        assert z.loc[z.class_id==0,'label'].eq('Normal').all()
        assert (z.correct<=z.support).all()
        for v in sf[sf.k==5].itertuples():
            normal = z[(z.method==v.method)&(z.class_id==0)]
            assert np.isclose(1-normal.recall.item(),v.normal_far)
    for _,sub in s.groupby(['dataset','fold',s.fields.map(lambda x:tuple(sorted(x.split('|'))))]):
        assert sub.macro_f1.nunique()==1
    print('PASS',len(s),'models/budgets,',len(t),'steps,',len(p),'held-out rows')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=Path('verified/industrial_cv3'))
    audit(parser.parse_args().out)
