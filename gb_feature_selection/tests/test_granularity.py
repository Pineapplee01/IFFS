import unittest
import numpy as np
import pandas as pd
from gbfs.balls import BallTree, bic_improvement
from gbfs.selector import LocalSelector
from gbfs.information import global_bins
from scripts.xiiotid_smoke import COLS, numeric_fields
from scripts.xiiotid_pilot import assign_groups


class TestGranularity(unittest.TestCase):
    def test_frozen_quantiles_and_counts(self):
        x = np.arange(200)
        X = np.column_stack([x,x%2,x%5]).astype(float)
        codes, cuts = global_bins(X,return_cuts=True)
        np.testing.assert_array_equal(codes[:,2], x%5)
        for j,c in enumerate(cuts):
            np.testing.assert_array_equal(codes[:,j], np.searchsorted(c,X[:,j]))
        y = (x//20)%2
        sel = LocalSelector(3,candidate_encoding='quantile').fit(X,y,list('abc'))
        heldout = X[:20]+1000
        rows = sel.local_counts(heldout,y[:20],['a','b'],'validation')
        for step in (1,2,3):
            self.assertEqual(sum(r['count'] for r in rows if r['step']==step),20)
        self.assertTrue(all(np.isinf(r['threshold']) for r in rows if r['count']))

    def test_minorities_change_even_when_majority_stays_constant(self):
        X = np.repeat([0., 1.], 100).reshape(-1, 1)
        y = np.repeat([0, 1, 0, 2], [60, 40, 60, 40])
        self.assertEqual(BallTree().fit(X, y).n_leaves, 1)
        tree = BallTree(purity_mode='bic').fit(X, y)
        self.assertEqual(tree.n_leaves, 2)
        self.assertEqual(sum(tree.stops.values()), 2)
        self.assertAlmostEqual(bic_improvement(y, X[:,0]>0), 80-np.log2(200))

    def test_bic_rejects_uninformative_split(self):
        X = np.arange(400.).reshape(-1,1)
        for y in (np.zeros(400,int), np.arange(400)%2):
            tree = BallTree(purity_mode='bic').fit(X, y)
            self.assertEqual(tree.n_leaves, 1)
            self.assertEqual(tree.supervised_stops, 1)

    def test_boolean_fields(self):
        x = pd.DataFrame({c:['1','0','-'] for c in COLS})
        for c in COLS[4:8]:
            x[c] = ['TRUE','False','-']
        numeric_fields(x)
        for c in COLS:
            np.testing.assert_allclose(x[c].to_numpy(dtype=float,na_value=np.nan), [1,0,np.nan])

    def test_groups_disjoint(self):
        frame = pd.DataFrame(dict(vector_group=np.repeat(np.arange(30),2),
                                  class1=np.tile(['A','B'],30)))
        roles = assign_groups(frame, 4)
        self.assertEqual(set(roles), {'train','val','test'})
        self.assertTrue((roles.groupby(frame.vector_group).nunique()==1).all())
