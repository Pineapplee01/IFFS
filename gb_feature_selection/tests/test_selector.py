import unittest
from unittest.mock import patch

import numpy as np

from gbfs.exchange import exchange
from gbfs.selector import select
from gbfs.simulation import fixture, mechanism


class SelectorTest(unittest.TestCase):
    def test_prefix_invariance_and_traces(self):
        x,y,g = fixture()
        tr = g != 0
        args = (x[tr], y[tr], g[tr])
        long, logs = select(*args, k=4, methods=("GB_local", "SplitMean"))
        short, _ = select(*args, k=3)
        self.assertEqual(short["GB_local"], long["GB_local"][:3])
        for name,width in (("GB_local",6),("SplitMean",4)):
            for i, trace in enumerate(logs[name],1):
                self.assertEqual(trace["pre"], long[name][:i])
                self.assertEqual(len(trace["short"]), min(width, 8-i))
                self.assertEqual(len(trace["counts"]), 2)
                self.assertEqual(len(trace["scores"][0]),4)
                scores = np.mean(trace["scores"],axis=1)
                self.assertAlmostEqual(scores[trace["short"].index(trace["pick"])], max(scores))

    def test_swap_ties_keep_original(self):
        x,y,g = fixture()
        with patch("gbfs.exchange.Review.validate", return_value=[0.4]*4):
            order, rows = exchange(x[g!=0], y[g!=0], g[g!=0], 17, list(range(5)))
        self.assertEqual(order, list(range(5)))
        self.assertEqual(len(rows), 15)
        self.assertFalse(any(r["accepted"] for r in rows))

    def test_known_anchor_and_free_search_are_distinct(self):
        cfg = dict(n=512, p=.5, q=.05, seeds=[0], processes=["xor2"], methods=["GB_local"])
        row = mechanism(cfg)[0]
        self.assertEqual(row["fixed_hit"], 1)
        self.assertLessEqual(row["complete"], row["free_hit"])
        self.assertLess(row["c_global_mi"], row["c_score"])
