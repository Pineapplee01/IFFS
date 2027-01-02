import unittest
import numpy as np
from scripts.c1_ablation import modal_check, combine, rescore, winner, inner_codes, METHODS


def evidence(n=100):
    v=lambda a:np.array(a, dtype=float)
    return dict(n=n,err=v([1,10,1,1,1,1]),base_err=v([40,50,40,40,1,40]),
                valid=np.array([True,True,True,True,True,False]),support=v([100,100,100,10,100,100]),
                checked=v([.6,.5,.4,.3,.2,.1]),after=v([.02,.01,.35,.001,0.,0.]))


class CandidateTests(unittest.TestCase):
    def test_mode_does_not_learn_from_unknown(self):
        a=np.array([1]*8+[3]*8,np.uint8)
        b=np.array([0]*7+[1]+[1]*8,np.uint8)
        # 2 is unobserved, -1 and 6 are unknown, all use the global mode 1.
        y=np.array([1,3,2,-1,6])
        x=np.array([0,1,1,1,-1])
        self.assertEqual(modal_check(a,b,y,x),(1,2,2))

    def test_signals_are_separate(self):
        d=combine([evidence(),evidence()])
        np.testing.assert_array_equal(d['main'],[1,0,0,0,0,0])
        np.testing.assert_array_equal(d['copy'],[1,0,1,0,0,0])
        np.testing.assert_array_equal(d['res'],[1,1,0,0,1,0])
        d=combine([evidence(),evidence(40)])
        self.assertFalse(d['main'].any())

    def test_guard_review_and_zero_gain_fallback(self):
        d=combine([evidence()])
        b=np.array([.8,.6,.5,.4,.3,.2])
        j=np.array([.0,.0,.0,.0,.2,.0])
        pick=lambda v:winner(v)[0]
        modes=rescore('GB',b,d,j,d)
        self.assertEqual(pick(modes['GB']),0)
        self.assertEqual(pick(modes['GB_guard']),1)
        self.assertEqual(pick(modes['GB_review']),4)
        self.assertEqual(pick(modes['GB_res']),2)
        self.assertEqual(pick(rescore('KM',b,d,np.zeros(6))['KM_review']),1)
        self.assertEqual(pick(rescore('Tree',b[::-1],d,j)['Tree_review']),5)
        self.assertEqual(winner([.1,.2-1e-11,.2])[:2],(1,2))
        self.assertEqual(len(METHODS),20)

    def test_fold_local_encoding_and_availability(self):
        raw=np.array([[2.,1,2,1,7,1],[1,1,1,1,4,3],[1,2,3,4,15,16]])
        n=['Service','constant','b']
        a,b,v=inner_codes(raw,n,np.arange(4),np.arange(4,6))
        self.assertEqual(v.tolist(),[True,False,True])
        self.assertEqual(b[0].tolist(),[-1,0])
        self.assertFalse(np.any(a[1]))
        raw[:,4:]=1000
        x,_,v2=inner_codes(raw,n,np.arange(4),np.arange(4,6))
        np.testing.assert_array_equal(a,x)
        np.testing.assert_array_equal(v,v2)

