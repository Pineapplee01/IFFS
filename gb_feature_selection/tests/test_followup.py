import unittest
import numpy as np
from gbfs.balls import BallTree, gini_drop
from gbfs.information import global_bins
from scripts.encoding_followup import adaptive_codes, aligned_scores


class Followup(unittest.TestCase):
    def test_gini_and_majority(self):
        x = np.repeat([0.,1.],100)[:,None]
        y = np.repeat([0,1,0,2],[60,40,60,40])
        self.assertAlmostEqual(gini_drop(y,x[:,0]>0),.08)
        self.assertEqual(BallTree(purity_mode='gini').fit(x,y).n_leaves,2)
        t = BallTree(purity_mode='gini',min_gini_drop=.1).fit(x,y)
        self.assertEqual(t.supervised_stops,1)
        self.assertEqual(sum(t.stops.values()),1)
        self.assertEqual(BallTree(purity_mode='gain').fit(x,y).n_leaves,1)

    def test_weighted_gini_matches_impurity(self):
        rng = np.random.default_rng(43)
        y = rng.integers(0,5,400)
        side = np.arange(400)<70
        def impurity(values):
            return 1-((np.bincount(values)/len(values))**2).sum()
        expected = impurity(y)-.175*impurity(y[side])-.825*impurity(y[~side])
        self.assertAlmostEqual(expected,gini_drop(y,side))

    def test_aligned_copy_and_noise_correction(self):
        rng = np.random.default_rng(67)
        x = rng.normal(size=512)
        X = np.column_stack([x,x,rng.normal(size=512)])
        g = np.arange(512)%4
        y = (x>0).astype(int)
        for codes in [global_bins(X),adaptive_codes(X,g)]:
            plain = aligned_scores(codes,y,g,[0],rng,0)
            adjusted = aligned_scores(codes,y,g,[0],rng,5)
            self.assertAlmostEqual(plain[1],0)
            self.assertAlmostEqual(adjusted[1],0)
            self.assertLessEqual(adjusted[2],plain[2]+1e-12)
            self.assertTrue(np.isneginf(adjusted[0]))
