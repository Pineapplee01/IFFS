import unittest
from unittest.mock import patch
import numpy as np
from gbfs.balls import BallTree
from scripts.g1_balls import ProposalTree, trace_refinement, alternate, axis_seeds


class TestG1(unittest.TestCase):
    def build(self, x, y, depth=10):
        x = np.asarray(x, float).reshape(len(y),-1)
        opts = dict(min_leaf=32, purity_mode='bic', max_depth=depth, max_iter=15)
        old = BallTree(**opts).fit(x, y)
        new = ProposalTree(**opts).fit(x, y)
        g, h = old.predict(x), new.predict(x)
        reasons, events, parent = trace_refinement(old,new,g,h)
        np.testing.assert_array_equal(parent[h],g)
        _, inv = np.unique(x,axis=0,return_inverse=True)
        labels = np.empty(int(inv.max())+1, dtype=int)
        labels[inv.ravel()] = h
        self.assertTrue(np.array_equal(labels[inv.ravel()],h))
        return reasons,events,old,new

    def test_feasible_support_and_bic(self):
        x = np.repeat([0.,.08,1.],[70,70,2])[:,None]
        y = np.r_[np.zeros(70,int),np.ones(72,int)]
        reason,events,base,t = self.build(x,y,1)
        self.assertEqual((reason,base.n_leaves,t.n_leaves),(['accepted'],1,2))
        self.assertEqual((events[0]['first_small'],events[0]['new_small']),(2,70))
        self.assertEqual(self.build(x,y*0)[0],['rejected'])
        self.assertEqual(self.build(x,y,0)[0],['depth'])
        self.assertEqual(self.build(x[:63],y[:63])[0],['size'])
        self.assertEqual(self.build(x,1-y,1)[1],events)

    def test_structural_and_axis_failures(self):
        r,e,_,_=self.build(np.repeat([0.,1.],[70,31]),np.arange(101)%2)
        self.assertEqual(r,['indivisible'])
        self.assertEqual(e[0]['outside_largest'],31)
        r,_,_,_=self.build([[0,0]]*50+[[0,1]]*25+[[1,0]]*25,np.arange(100)%2)
        self.assertEqual(r,['no_axis'])
        r,e,_,_=self.build(np.repeat([0.,.001,1.],[70,70,2]),np.arange(142)%2)
        self.assertEqual(r,['no_valid'])
        self.assertEqual((e[0]['starts'],e[0]['valid']),(1,0))

    def test_original_legal_never_retried(self):
        x = np.repeat([0.,1.],[64,64])
        with patch('scripts.g1_balls.alternate',side_effect=AssertionError):
            self.assertEqual(self.build(x,np.arange(128)%2)[0],['bic'])
            self.assertEqual(self.build(x,x.astype(int),1)[0],['depth','depth'])

    def test_tie_breaks_and_routing(self):
        z = np.repeat([0.,.1,1.],[70,70,2])
        x = np.column_stack([z,z])
        tree=ProposalTree(min_leaf=32,purity_mode='bic',max_iter=15)
        t,detail=alternate(tree,x)
        self.assertEqual(detail['chosen_axis'],0)
        self.assertEqual(detail['valid'],2)
        y = np.repeat([0,1,1],[70,70,2])
        _,_,old,new=self.build(x,y)
        test=x[np.arange(500)%len(x)]
        self.assertTrue(np.array_equal(new.predict(test),new.predict(x)[np.arange(500)%len(x)]))
        ordered=np.repeat([0.,.1,.2],[35,35,35])[:,None]
        _,a,b=next(axis_seeds(ordered,32))
        self.assertEqual((a[0],b[0]),(0.,.1))

    def test_refinement_across_many_nodes(self):
        rng=np.random.default_rng(123)
        for n in [64,141,385,1500]:
            x = rng.choice([0.,.2,.3,1.],size=(n,4),p=[.62,.22,.14,.02])
            y = (x[:,0]>.1).astype(int)+2*(x[:,2]>.1).astype(int)
            r,events,old,new=self.build(x,y)
            self.assertEqual(len(r),old.n_leaves)
            self.assertGreaterEqual(new.n_leaves,old.n_leaves)

