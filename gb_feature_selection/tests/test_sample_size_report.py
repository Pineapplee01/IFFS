import itertools
import unittest
import pandas as pd
from reports.sample_size_report import control_comparisons, paired_metrics, METHODS, SEEDS


class P1ReportTests(unittest.TestCase):
    def test_deterioration_and_same_seed_joint_decision(self):
        rows=[]
        for method,p,k,s,f in itertools.product(METHODS,(1,100),(5,12),SEEDS,(1,2,3)):
            # Absolute F1 falls for all. At k=5 joint crosses 0 while GB retains
            # positive incremental utility in four seeds. At k=12 both improve U.
            score = (.50 if p==1 else .73) + .002*f
            if method=='joint':
                score += .03 if p==100 else (-.02 if k==5 else .05)
            if method=='GB':
                score += .02 if p==100 else ((.01 if s!=42 else -.03) if k==5 else .07)
            rows.append(dict(ds='X',seed=s,fold=f,p=p,k=k,method=method,branch='refit',
                             rf='scaled',macro_f1=score,rare=.5,far=.1,attack=.9,loss_bits=.4,zero_true=0.))
        seeds, summary, pair, decisions = paired_metrics(pd.DataFrame(rows))
        self.assertEqual(len(seeds),5*2*2*7)
        primary = decisions.query('k==5 and p==1').iloc[0]
        self.assertAlmostEqual(primary.d,2.2)
        self.assertAlmostEqual(primary.dd,3.2)
        self.assertAlmostEqual(primary.du_joint,-5.)
        self.assertTrue(primary.positive_to_nonpositive)
        self.assertTrue(primary.consistent)
        self.assertEqual(primary.simultaneous_seeds,4)
        other = decisions.query('k==12 and p==1').iloc[0]
        self.assertFalse(other.mean_pass)
        self.assertAlmostEqual(other.dk,-.2)
        self.assertTrue(decisions.query('p==100').dd.eq(0).all())
        self.assertTrue(summary.query("method=='joint'").d_ties.eq(5).all())
        controls = control_comparisons(seeds, decisions)
        condition = controls.query("k==5 and p==1").set_index('method')
        self.assertTrue(condition.loc['GB','consistent'])
        self.assertAlmostEqual(condition.loc['KM','d'], 2.)
        self.assertEqual(condition.loc['KM','simultaneous_seeds'], 5)

