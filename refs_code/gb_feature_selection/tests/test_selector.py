import unittest
import numpy as np
from gbfs.balls import BallTree
from gbfs.information import scores, global_bins, conditional_entropy
from gbfs.selector import LocalSelector
from gbfs.simulation import make


class Mechanisms(unittest.TestCase):
    def test_copied_feature_has_zero_increment(self):
        x = np.arange(256)
        X=np.column_stack([x,x,np.log1p(x)]).astype(float); y=(x>128).astype(int)
        vals,_,_=scores(X,y,np.zeros(256,int),[0])
        for _,raw,net in vals:
            self.assertGreater(raw,.9)
            self.assertAlmostEqual(net,0.,places=12)

    def test_purity_stops_but_geometric_control_splits(self):
        x = np.arange(128).reshape(-1,1).astype(float); y=np.zeros(128,int)
        self.assertEqual(BallTree(8,.95).fit(x,y).n_leaves,1)
        t=BallTree(8,.95).fit(x)
        self.assertGreater(t.n_leaves,1)
        self.assertGreaterEqual(np.bincount(t.predict(x)).min(),8)

    def test_xor_condition(self):
        x,y,_=make(8,32000); group=(2*x[:,0]+x[:,1]).astype(int)
        rank,_,_=scores(x,y,group,[0,1]); vals={i:v for i,_,v in rank}
        self.assertTrue(.45<vals[2]<.55);self.assertAlmostEqual(vals[3],0.)
        # c remains uninformative given just a.
        p,_,_=scores(x,y,x[:,0].astype(int),[0]);self.assertLess(dict((i,v) for i,_,v in p)[2],.004)

    def test_validation_routing_preserves_sample_counts(self):
        X,y,names=make(9,256)
        sel=LocalSelector(2,'purity',True,9,min_leaf=10).fit(X,y,names)
        val = sel.local_counts(X[:32],y[:32],list('abcd'),'validation')
        for step in (1,2): self.assertEqual(sum(q['count'] for q in val if q['step']==step),32)
