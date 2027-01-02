import unittest

import numpy as np

from scripts.p1_curve import (SCALES, aligned_proba, heldout_codes, nested, profile,
                              refine, route_joint)
from scripts.safe_rank import encode
from scripts.p1_support import check_chosen, empirical_entropy, ids, support


class P1CurveTests(unittest.TestCase):
    def test_joint_mixed_group_needs_a_varying_candidate(self):
        # Group 0 has mixed labels and constant candidates. Group 1 varies but
        # is pure. Only the two records of group 2 can contribute positive CMI.
        q = np.array([[0,0,1,1,2,2],[3,3,1,2,2,3],[1,1,0,0,4,4]])
        y = np.array([0,1,0,0,0,1])
        g = ids(q,[0])
        all_ids = ids(q,range(len(q)))
        audit = support(g,y,all_ids)
        self.assertEqual((audit['mixed_n'],audit['varying_n']), (4,2))
        self.assertAlmostEqual(empirical_entropy(g,y)-empirical_entropy(all_ids,y), 1/3)
        self.assertEqual(support(g,y,ids(q,[0,2]))['varying_n'], 0)
        gain, conditional = check_chosen(g, y, q[1], empirical_entropy(g,y))
        self.assertAlmostEqual(gain,1/3)
        self.assertAlmostEqual(conditional,2/3)
        self.assertEqual(check_chosen(g,y,q[2],empirical_entropy(g,y)), (0.,0.))

    def test_nested_exact_when_possible_and_huge_group(self):
        g = np.r_[np.zeros(200, int), np.arange(1,801)]
        y = np.arange(len(g))%5
        ids, entry, level = nested(y,g,120,5)
        self.assertTrue(np.array_equal(level, nested(y,g,120,5)[2]))
        np.testing.assert_array_equal(entry[g],level)
        self.assertGreaterEqual(entry[0],30)
        self.assertEqual(len(ids),801)
        for p in SCALES:
            self.assertEqual(np.sum(level<=p),10*p)
            self.assertFalse(np.intersect1d(g[level<=p],g[level>p]).size)

    def test_heldout_routing_unknown_and_rare(self):
        tr = np.arange(40)
        te = np.arange(40,43)
        raw = np.stack([np.arange(43)%3, np.arange(43), np.zeros(43)]).astype(float)
        raw[2,0]=1.
        raw[:,40:]=[[9,1,np.nan],[43,-4,np.nan],[1,0,np.nan]]
        names = ['Service','num','rare']
        _,q,kept,params = encode(raw,tr,names)
        params['Service']['mode'] = 0
        test = heldout_codes(raw,tr,te,names,kept,params,q)
        self.assertEqual(test[0].tolist(),[-1,1,0])
        self.assertEqual(test[1].tolist(),[9,0,4])
        self.assertEqual(test[2].tolist(),[1,0,0])

    def test_unknown_never_matches_neighboring_bin(self):
        q = np.array([[0,0,1,1],[1,2,0,1]],dtype=np.uint8)
        tq = np.array([[1,1,0,-1,0],[-1,1,1,1,0]])
        g,gt=route_joint(q,tq)
        self.assertEqual(gt.tolist(),[-1,int(g[3]),int(g[0]),-1,-1])
        p = profile(g,gt,np.arange(4)%2)
        self.assertEqual(p['unseen'],.6)
        self.assertEqual(p['small_mass'],1.)
        _,child=refine(g,gt,np.zeros(4,int),np.zeros(5,int))
        np.testing.assert_array_equal(child,gt)

    def test_missing_class_kept_in_probabilities(self):
        prob = np.array([[.3,.7],[.8,.2]])
        out = aligned_proba(prob,np.array([0,2]),4)
        np.testing.assert_array_equal(out[:,[0,2]],prob)
        np.testing.assert_array_equal(out[:,[1,3]],np.zeros((2,2)))

