import unittest
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from reports.crossfit_report import aggregate, class_metrics, compare, paired, ranks
from reports.crossfit_diagnostics import attribute_field_gaps


class P2ReportTests(unittest.TestCase):
    def test_constant_and_tied_vectors(self):
        rec=compare([0.,0.,0.],[0.,0.,0.])
        self.assertTrue(np.isnan(rec['rho']))
        self.assertTrue(np.isnan(rec['unique_hit']))
        self.assertEqual(rec['first'],1)
        self.assertAlmostEqual(rec['random_hit'],1/3)
        a=[.1,.2,.4,.4]; b=[.4,.1,.3,.2]
        self.assertAlmostEqual(compare(a,b)['rho'],spearmanr(a,b).statistic)
        self.assertEqual(compare(a,b)['left_tied'],1)
        self.assertEqual(compare(a,b)['right_tied'],0)
        self.assertEqual(compare(a,b)['first'],0)
        r,best=ranks([0,.4-5e-11,.4,.3])
        np.testing.assert_allclose(r,[4,1.5,1.5,3])
        self.assertEqual(best.tolist(),[1,2])

    def test_fold_balance_and_common_valid_pairs(self):
        rows=[]
        for method,vals in [('GB',[1.,np.nan,.6,.8]),('joint',[.3,.5,np.nan,.4]),
                            ('KM',[1.,.4,.6,.5]),('Tree',[0.,.4,.1,.5])]:
            for i,v in enumerate(vals):
                rows.append(dict(ds='Edge',seed=123,fold=i//2,side=i%2,method=method,rho=v))
        df=pd.DataFrame(rows)
        _,s=aggregate(df,['ds','method'],['rho'])
        self.assertAlmostEqual(s.query("method=='GB'").rho.iloc[0],.85)
        _,p=paired(df,['ds'],['rho'])
        joint=p.query("baseline=='joint'").iloc[0]
        self.assertAlmostEqual(joint.rho,.55)
        self.assertEqual(joint.rho_n,2)

    def test_absent_label_stays_in_f1(self):
        f,r=class_metrics([[0,0,0],[0,2,1],[0,1,3]])
        self.assertTrue(np.isnan(r[0]))
        np.testing.assert_allclose(f,[0,2/3,3/4])

    def test_posthoc_field_contributions_have_common_denominator(self):
        rows=[]
        for protocol,sides in [('P1',['outer']),('P2',['A','B'])]:
            for ds,field in [('Edge','http.request.method'),('X','Des_port')]:
                for p in (1,3,100):
                    for i in range(15):
                        for side in sides:
                            for label in ('c1','c2'):
                                rows.append(dict(protocol=protocol,ds=ds,p=p,mode='raw',
                                    seed=i//3,fold=i%3+1,side=side,label=label,
                                    field_gb=field if i<3 else 'other',field_joint='j',
                                    macro_f1_gb=.58 if i<3 else .48,macro_f1_joint=.5))
        selected,agg=attribute_field_gaps(pd.DataFrame(rows))
        self.assertEqual(len(selected),270)
        np.testing.assert_allclose(agg.loc[agg.subset=='other','contribution_pp'],-1.6)
        np.testing.assert_allclose(agg.loc[agg.subset!='other','contribution_pp'],1.6)
        self.assertEqual(len(agg),24)

