import unittest
import numpy as np

from scripts.p1_curve import route_joint
from scripts.p1_support import ids
from scripts.p2_crossfit import partitions, split_groups, top, transform
from scripts.p2_audit import inspect_winners


class CrossfitTests(unittest.TestCase):
    def test_halves_are_disjoint_nested_and_not_refit_by_later_blocks(self):
        levels = np.repeat([1,3,100], [120,240,1000])
        groups = np.arange(len(levels))//2
        groups[:14] = 0
        labels = (groups*7+2)%11
        halves = split_groups(groups,labels,levels,45,8)
        self.assertFalse(np.intersect1d(groups[halves],groups[~halves]).size)
        for p in (1,3,100):
            ix = levels<=p
            h = split_groups(groups[ix],labels[ix],levels[ix],45,8)
            np.testing.assert_array_equal(halves[ix], h)
            self.assertEqual(2*h.sum(),len(h))
        with self.assertRaises(AssertionError):
            split_groups(np.zeros_like(groups),labels,levels,45)

    def test_fit_encoding_ignores_validation_values(self):
        raw=np.array([[1.,2,3,1,3,4,2,1],[0,1,2,3,4,5,0,4],[2,2,2,2,2,3,4,5]])
        names=['Service','f','train_constant']
        a,qa,bq,held,kept=transform(raw,names,5)
        self.assertEqual(kept,names[:2])
        self.assertEqual(held[0].tolist(),[-1,1,0])
        np.testing.assert_array_equal(bq.astype(int)-1,held)
        raw[:,5:]=[[123,125,128],[100,-200,300],[0,4,5]]
        a2,qa2,*_=transform(raw,names,5)
        np.testing.assert_array_equal(a[:,:5],a2[:,:5])
        np.testing.assert_array_equal(qa,qa2)

    def test_unseen_joint_tuples_do_not_collapse(self):
        fit=np.array([[0,1,0,1],[1,0,1,0]],np.uint8)
        val=np.array([[0,1,1,-1,-1],[0,1,0,0,1]],np.int16)
        _,link=route_joint(fit,val)
        self.assertEqual(int((link<0).sum()),4)
        self.assertEqual(np.unique(ids(val+1,[0,1])).size,5)

    def test_heldout_routes_and_one_group(self):
        x=np.zeros((80,2)); y=np.arange(80)%2
        by,held,stops=partitions(x,y,42,np.array([[4.,-1],[1,0]]))
        self.assertEqual(sum(stops.values()),1)
        for name in ('GB','KM','Tree'):
            self.assertTrue(np.all(by[name]==0))
            np.testing.assert_array_equal(held[name],[0,0])
        np.testing.assert_array_equal(top([.02,.2-5e-11,.2,.02]),[1,2])

    def test_verification_can_leave_some_fitted_leaf_ids_unoccupied(self):
        y=np.array([0,1,0,1])
        q=np.array([[0,0,1,1],[0,1,0,1]],np.uint8)
        sample=dict(selected='candidate', frozen=dict(gains=[1.],profile=dict(h_y=1.,groups=2)))
        case=dict(methods={m:sample for m in ['GB','KM','Tree','joint']},
                  prefix=['given'],candidates=['candidate'])
        audit=inspect_winners(q,y,np.array([1,1,3,3]),np.array([0,0,1,1]),
                              case,['given','candidate'],'frozen')
        self.assertAlmostEqual(audit['candidate']['given'],1.)

