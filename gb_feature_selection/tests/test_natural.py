"""Full-search consistency, rebuild and score attribution tests."""
import unittest
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from scripts.full_methods import sfs,SFS,split2
from scripts.full_nrs import reduce_nrs,deletion
from scripts.natural_pair import explain
from gbfs.information import conditional_entropy
from scripts.gb_baseline_compare import load_module,REFS


class Natural(unittest.TestCase):
    def test_complete_acceptance(self):
        rng=np.random.default_rng(88)
        original=SFS.GBFI.two_means_split
        try:
            SFS.GBFI.two_means_split=lambda self,x:split2(x)
            for n in (45,117,350):
                a=rng.random((n,9))
                a[:,0]=rng.integers(0,2,n)
                y=rng.integers(0,4,n)
                ref=SFS.SFS_GBC(pd.DataFrame(np.c_[a,y]))
                result=ref.run(sigmas=[1.3],lanbda=.96)[0]
                selected,trace=sfs(a,y)
                self.assertEqual(selected,result)
                self.assertEqual(len(trace),a.shape[1])
                for r in trace:self.assertAlmostEqual(r['gc'],ref.GC_list[r['field']],places=9)
        finally:SFS.GBFI.two_means_split=original

    def test_delete(self):
        rng=np.random.default_rng(792)
        a=rng.random((90,4))
        y=np.arange(90)%3
        data=np.c_[a,y,np.arange(90)]
        groups=[np.flatnonzero(y==c) for c in range(3)]
        src=load_module('nrs',REFS/'CFS'/'GBNRS.py')
        obj=src.GBList(data,False,[src.GranularBall(data[ix]) for ix in groups])
        with threadpool_limits(limits=1):
            for j in range(4):
                avg=np.mean([round(b.purity,3) for b in obj.re_division(j)])
                self.assertAlmostEqual(avg,deletion(a,y,groups,j))
            chosen,trace=reduce_nrs(a,y)
        self.assertTrue(len(chosen)==1 or len(trace)==5)
        self.assertEqual(len(chosen),4-sum(t['remove'] for t in trace[1:]))
        for r in trace[1:]:
            if r['remove']: self.assertGreater(r['rebuild']['pure'],0)

    def test_additive(self):
        rng=np.random.default_rng(32)
        g=rng.integers(0,12,120)
        y=rng.integers(0,3,120)
        q=rng.integers(0,4,(3,120))
        y[g==11]=0
        value=min(conditional_entropy(y,g*4+c,3)-conditional_entropy(y,(g*4+c)*4+q[2],3)
                  for c in q[:2])
        parts=explain(g,q,y,[0,1],2,list('abc'),value)
        self.assertAlmostEqual(parts['bits'],value,places=10)
        self.assertTrue(0<parts['top_share']<=1)
