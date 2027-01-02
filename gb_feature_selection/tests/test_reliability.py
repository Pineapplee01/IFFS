import unittest
import numpy as np
from gbfs.holdout.reliability import contributions, halves, CheckedTree, reliable_scores
from gbfs.holdout.reliable_eval import matched_pairs


class ReliabilityTests(unittest.TestCase):
    def test_group_separation_and_heldout_reversal(self):
        g = np.zeros(200,dtype=int)
        groups = np.repeat(np.arange(100),2)
        h = halves(groups,42)
        self.assertTrue(np.all(h[::2]==h[1::2]))
        x = np.arange(200)%2
        self.assertAlmostEqual(contributions(g,x,x,1).sum(),1.)
        self.assertGreater(contributions(g,x,x,1,h).min(),.9)
        self.assertLess(contributions(g,x,x^h,1,h).max(),0.)
        self.assertTrue(np.allclose(contributions(g,g,x,1,h),0.))

    def test_shrinkage_and_group_effective_size(self):
        y = np.arange(120)%2
        x = np.stack([y,1-y]).astype(np.uint8)
        h = np.arange(120)//2%2
        for group,n in [(np.arange(120),120),(h,2)]:
            vals,ev = reliable_scores(x,y,np.zeros_like(y),[1],h,group)
            self.assertEqual(ev[0][1][0],n)
            self.assertEqual(vals[1],-np.inf)
            self.assertTrue(0<vals[0]<=1)

    def test_terminal_merge(self):
        y = np.arange(256)%2
        a = y[:,None].astype(float)
        tree = CheckedTree(min_leaf=8).fit_checked(a,y,y,'terminal')
        self.assertEqual(tree.n_leaves,1)
        self.assertEqual(len(tree.merge),1)
        self.assertEqual(sum(tree.stops.values()),tree.n_leaves+len(tree.merge))
        self.assertTrue((tree.predict(a)==0).all())
        tree = CheckedTree(min_leaf=8).fit_checked(a,y,np.arange(256)//2%2,'terminal')
        self.assertEqual(tree.n_leaves,2)
        self.assertEqual(len(np.unique(tree.predict(a))),2)

    def test_contributions_equal_conditional_entropy_drop(self):
        from gbfs.information import conditional_entropy
        rng=np.random.default_rng(2024)
        g,x,y=[rng.integers(0,b,4000) for b in (8,10,5)]
        expected=conditional_entropy(y,g,5)-conditional_entropy(y,g*10+x,5)
        self.assertAlmostEqual(contributions(g,x,y,8).sum(),expected,places=10)

    def test_no_cascading_collapse(self):
        x = np.repeat(np.arange(4),100)
        a = np.stack([x//2,x%2],1).astype(float)
        tree = CheckedTree(min_leaf=8).fit_checked(a,x,x%2,'terminal')
        self.assertGreaterEqual(tree.n_leaves,2)
        ids=tree.predict(a)
        self.assertEqual(set(ids),set(range(tree.n_leaves)))
        self.assertEqual(sum(tree.stops.values()),tree.n_leaves+len(tree.merge))

    def test_intervention(self):
        g = np.repeat(np.arange(4),80)
        v = np.arange(len(g))%5
        p = matched_pairs(g,v,np.arange(4),np.random.default_rng(2))
        self.assertEqual(len(set(map(len,p))),1)
        for arm in p:
            self.assertEqual(len(np.unique(arm)),arm.size)
            self.assertTrue((g[arm[:,0]]==g[arm[:,1]]).all())
            self.assertTrue((v[arm[:,0]]!=v[arm[:,1]]).all())
        self.assertIsNone(matched_pairs(g,v,np.ones(4),np.random.default_rng(2)))
