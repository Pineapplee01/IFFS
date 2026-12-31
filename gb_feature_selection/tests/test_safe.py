"""Round-trip checks for leakage controls and compiled conditional counts."""
import ctypes
import unittest
import numpy as np
from scripts.safe_registry import OUT, allocate, union
from scripts.safe_rank import score, encode
from gbfs.information import conditional_entropy

class SafeTests(unittest.TestCase):
    def test_union(self):
        a=union(np.array([0,0,1,2]),np.array([0,1,1,2]))
        self.assertTrue(a[0]==a[1]==a[2]!=a[3])
        y=np.arange(300)%3
        ix=allocate(y,np.arange(300)//3,[.7,.1,.2],np.random.default_rng(42))
        self.assertTrue(np.all(ix[::3]==ix[1::3]) and set(ix)=={0,1,2})

    def test_fit(self):
        a=np.array([[np.nan,1,2,3,100],[2,3,2,np.nan,4],[1,1,1,1,0]])
        z,q,cols,_=encode(a,np.arange(4),['n','Service','constant'])
        self.assertEqual(cols,['n','Service'])
        self.assertEqual(z[0,0],.5)
        self.assertLess(z[1,4],0)
        a[:,-1]=0
        b,r,_,_=encode(a,np.arange(4),['n','Service','constant'])
        np.testing.assert_array_equal(q,r)
        np.testing.assert_array_equal(z[:,:4],b[:,:4])

    @unittest.skipUnless((OUT/'counts.so').exists(),'compile safe_counts on server first')
    def test_counts(self):
        lib=ctypes.CDLL(str((OUT/'counts.so').resolve()))
        rng=np.random.default_rng(22)
        for n in (100,9000):
            q=rng.integers(0,17,(6,n),dtype=np.uint8)
            q[5]=q[0]
            g=rng.integers(0,5,n)
            y=rng.integers(0,8,n)
            result=score(q,y,g,q[:2],[0,1],lib)
            for j in range(2,6):
                ref=min(conditional_entropy(y,g*17+c,8)-conditional_entropy(y,(g*17+c)*17+q[j],8) for c in q[:2])
                self.assertAlmostEqual(ref,result[j],places=10)
