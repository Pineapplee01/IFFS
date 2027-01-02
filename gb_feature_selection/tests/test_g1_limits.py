"""Exhaustively compare two information bounds with all partitions of six codes."""
import unittest
import numpy as np
from scripts.g1_limits import bound
from scripts.g1_limitcheck import conditional


def partitions(sequence,n):
    if len(sequence)==n:
        yield np.asarray(sequence,dtype=int)
        return
    for v in range(max(sequence)+2):
        yield from partitions(sequence+[v],n)


class TestLimits(unittest.TestCase):
    def test_all_set_partitions(self):
        # Six distinct prefix cells with unequal frequencies. A refinement cannot split a cell.
        p=np.repeat(np.arange(6),[4,8,3,7,5,12])
        g=np.zeros(len(p),int)
        candidates=list(partitions([0],6))
        self.assertEqual(len(candidates),203)
        rng=np.random.default_rng(4242)
        tight=[0,0]
        for trial in range(12):
            y=(p+rng.integers(0,3,len(p)))%4
            t=rng.integers(0,2,len(p)) if trial else p%2
            b=rng.integers(0,3,len(p)) if trial else t
            gap,cap_y,cap_q=bound(g,p,y,t,b,1)
            self.assertAlmostEqual(gap[0],conditional(y,b)-conditional(y,t))
            tight[int(cap_y[0]>cap_q[0])]+=1
            for assignment in candidates:
                u=assignment[p]
                diff=conditional(y,list(zip(u,b)))-conditional(y,list(zip(u,t)))
                self.assertLessEqual(diff,min(cap_y[0],cap_q[0])+1e-11)
        self.assertTrue(min(tight)>0)

