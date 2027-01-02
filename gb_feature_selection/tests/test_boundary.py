import unittest
import numpy as np
from gbfs.holdout.boundary import contrast,index_edges,graph,select,MODES,incremental,describe

class TestBoundary(unittest.TestCase):
    def test_contrast(self):
        h=np.zeros((2,2,2,2),dtype=int)
        h[0,0,:,0]=32;h[1,1,:,1]=32
        e=index_edges([(0,0,1,1,1.)])
        self.assertAlmostEqual(contrast(h,e),.8)
        h[1,:,1]=0
        self.assertEqual(contrast(h,e),0)
    def test_edges(self):
        h=np.array([[90,10],[60,40],[10,90],[20,80]])
        mu=np.array([[0.],[1.],[.1],[.9]])
        e,r=graph(h,mu,np.zeros(4),42,'Full')
        self.assertEqual([x[2] for x in e],[2,3,0,1])
        self.assertTrue(len(r)>0)
        p,_=graph(h,mu,np.zeros(4),42,'Shuffle')
        self.assertEqual(sorted(x[2] for x in e),sorted(x[2] for x in p))
    def test_paths(self):
        rng=np.random.default_rng(5)
        q=rng.integers(0,7,(6,1200),dtype=np.uint8)
        y=((q[0]+q[1]+q[2])>8).astype(int)
        inp=q,y,list('abcdef'),np.arange(len(y)),42
        targets=None
        for m in MODES:
            a=select(*inp,m,targets,k=4)
            self.assertEqual(len(set(a['cols'])),4)
            counts=[r['balls'] for r in a['steps']]
            if m=='Full':targets=counts
            if m.startswith('Tree'):self.assertEqual(counts,targets)
            elif m!='Rebuild':self.assertEqual(counts,sorted(counts))
            self.assertTrue(all(s['min_size']>=32 for s in a['steps']))
