import unittest

import numpy as np

from gbfs.balls import balls, group
from gbfs.information import discretize, local_gains, mi


class InformationTest(unittest.TestCase):
    def test_weighted_information_identity(self):
        rng = np.random.default_rng(37)
        b, y = rng.integers(0, 4, (2, 600))
        z = rng.integers(0, 5, (600, 8))
        expected = [sum((b==i).mean() * mi(col[b==i], y[b==i]) for i in range(4))
                    for col in z.T]
        np.testing.assert_allclose(local_gains(b,z,y), expected, atol=1e-12)

    def test_constant_field_and_ties(self):
        z = discretize(np.column_stack([np.ones(100), np.arange(100) % 4]))
        self.assertEqual(np.unique(z[:,0]).size, 1)
        self.assertEqual(np.unique(z[:,1]).size, 4)
        self.assertEqual(mi(z[:,0],z[:,1]), 0.)

    def test_blind_count_and_train_routing(self):
        rng = np.random.default_rng(8)
        x = rng.normal(size=(640, 3))
        y = rng.integers(0, 3, size=len(x))
        regions, routed = balls(x, y, holdout=x)
        np.testing.assert_array_equal(regions, routed)
        blind, routed = group("Blind", x, y, regions, 42, x)
        self.assertEqual(len(np.unique(regions)), len(np.unique(blind)))
        np.testing.assert_array_equal(blind, routed)
        self.assertGreaterEqual(np.bincount(regions).min(), 30)
