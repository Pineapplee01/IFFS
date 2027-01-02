import os
import unittest
from unittest.mock import patch
import numpy as np
from scripts.safe_rank import encode

with patch.dict(os.environ, {'SWAP_OUT':'runs/test_complement'}):
    from scripts.complement_audit import codes, check
    from scripts.group_swap import joint_ids


class ComplementTests(unittest.TestCase):
    def test_codes_fit_dev_only(self):
        train = np.arange(30)
        raw = np.stack([np.arange(32,dtype=float),np.arange(32)%3,np.zeros(32)])
        raw[1,30:] = [5,np.nan]
        raw[2,0] = 1
        names = ['num','Service','rare']
        _, q, _, _ = encode(raw,train,names)
        for i,name in enumerate(names):
            np.testing.assert_array_equal(codes(raw[i],name,train)[train],q[i])
        self.assertEqual(codes(raw[1],'Service',train)[30],-1)

    def test_conditioning_and_fallback(self):
        train = np.arange(100)
        test = np.arange(100,120)
        y = np.arange(120)%2
        g = np.zeros(120,dtype=int)
        labels = ['a','b']
        useful = check(g,y,y,train,test,labels,True)
        self.assertAlmostEqual(useful['train_score'],1.)
        self.assertGreater(useful['gain_bits'],.8)
        fine = joint_ids(y[None],[0])
        self.assertAlmostEqual(check(fine,y,y,train,test,labels,True)['train_score'],0.)
        g[test]=1
        unseen = check(g,y,y,train,test,labels,False)
        self.assertAlmostEqual(unseen['gain_bits'],0.)
        self.assertEqual(unseen['unseen'],1.)
