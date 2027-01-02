import pandas as pd
from gbfs.holdout.cohort import allocate, canonical_tokens, SEEDS
import unittest
import numpy as np
from gbfs.holdout.registry import check_partition
from gbfs.holdout.ranking import encode
from gbfs.holdout.evaluation import choices, BUDGETS
from unittest.mock import patch


class TestHoldout(unittest.TestCase):
    def test_categorical_format(self):
        s = pd.Series(['0', '0.0', '1.00', 'HTTP/1.0', '0x00000000', '127.0.0.1'])
        self.assertEqual(canonical_tokens(s).tolist(),
                         ['0','0','1','HTTP/1.0','0x00000000','127.0.0.1'])

    def test_all_fields_vary_by_training_partition(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from gbfs.holdout.evaluation import export
        rows = [dict(dataset='Edge',task=t,seed=s,method=m,k=k,macro_f1=.5,
                     balanced_accuracy=.5,accuracy=.5,mcc=0.)
                for s in SEEDS for t in ('binary','multiclass')
                for m,k in [('All',35+s%2)]+[(m,k) for m in ('P1-BIC','MI','CMIM') for k in BUDGETS]]
        with TemporaryDirectory() as d:
            export(rows,['Edge'],Path(d))
            with self.assertRaises(ValueError):
                export(rows[:-1]+[rows[0]],['Edge'],Path(d))

    def test_group_integrity_and_class_coverage(self):
        groups = np.repeat(np.arange(100),3)
        y = np.tile(np.arange(3),100)
        for seed in SEEDS:
            split = allocate(y,groups,[.7,.1,.2],np.random.default_rng(seed))
            tab = check_partition(y,split,[groups])
            self.assertEqual(tab.sum(),300)
            split[0]=(split[0]+1)%3
            with self.assertRaisesRegex(ValueError,'group leakage'):
                check_partition(y,split,[groups])

    def test_holdout_only_values(self):
        x = np.array([[0.,1.,0.,1.,8.,np.nan],[1.,2.,3.,4.,900.,np.nan]])
        z,q,names,p = encode(x,np.arange(4),['Protocol','value'])
        self.assertEqual(p['value']['median'],2.5)
        self.assertEqual(p['value']['max'],4)
        self.assertLess(z[0,4],0)
        self.assertEqual(q.shape,(2,4))
        x[:,4:]=9999
        zz,qq,_,_=encode(x,np.arange(4),names)
        np.testing.assert_array_equal(qq,q)
        np.testing.assert_array_equal(zz[:,:4],z[:,:4])

    def test_budget_prefix_and_json(self):
        import json
        q = np.random.default_rng(11).integers(0,4,(15,360),dtype=np.uint8)
        def mock_score(q,y,g,c,ix,h):
            v=np.zeros(len(q)); v[ix]=-np.inf
            return v
        with patch('gbfs.holdout.evaluation.rank',return_value=(list(range(12)),[])), \
             patch('gbfs.holdout.evaluation.score',side_effect=mock_score):
            plan=list(choices(q,np.arange(360)%3,list(range(15)),None))
        json.dumps(plan,allow_nan=False)
        self.assertEqual(len(plan),3*len(BUDGETS)+1)
        for m,k,ix,detail in plan:
            self.assertEqual(k,len(set(ix)))
            if m=='P1-BIC':
                self.assertEqual(ix[:-1],list(range(k-1)))
                self.assertEqual(detail['balls'],sum(detail['stops'].values()))
