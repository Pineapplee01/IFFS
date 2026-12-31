import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from data_io import load_csv
from gbfs.balls import balls
from gbfs.evaluation import benchmark
from gbfs.information import discretize, local_gains, mi
from gbfs.selector import METHODS, select, shortlist
from gbfs.validation import prepare
from run_demo import fixture


class PipelineTest(unittest.TestCase):
    def test_conditional_signal_and_duplicate(self):
        a = np.repeat([0, 1], 200)
        b = np.tile([0, 1], 200)
        y = a ^ b
        regions = balls(a[:, None].astype(float), y)
        self.assertAlmostEqual(mi(b, y), 0)
        np.testing.assert_allclose(local_gains(regions, np.column_stack([a, b]), y), [0, 1])

    def test_purity_and_size_stopping(self):
        x = np.arange(100.0)[:, None]
        self.assertEqual(len(set(balls(x, np.zeros(100, dtype=int)))), 1)
        self.assertEqual(len(set(balls(x[:59], np.arange(59) % 2))), 1)

    def test_preprocessing_uses_training_values(self):
        a = np.array([[np.nan, 10], [2, 0], [0, 1]], dtype=float)
        x, _ = prepare(a, a)
        other, _ = prepare(a, np.full_like(a, 1e9))
        np.testing.assert_array_equal(x, other)
        self.assertTrue(np.isfinite(x).all())
        np.testing.assert_array_equal(discretize(np.array([[0], [0], [1]])), [[0], [0], [1]])

    def test_shortlist_guarantees_global_best(self):
        rank, short = shortlist((0,), np.arange(9), -np.arange(9))
        self.assertEqual(short, [8, 1, 2, 3, 4, 5])
        self.assertEqual(len(set(rank)), 8)

    def test_outer_fold_cannot_change_training_decisions(self):
        x, y, folds = fixture()
        cfg = dict(k=3, test_fold=0, seed=17, methods=["GB_local", "CMIM6_split"])
        result, trace = benchmark(x, y, folds, **cfg)
        y[folds == 0] = 2 - y[folds == 0]
        x[folds == 0] = 0
        changed, other = benchmark(x, y, folds, **cfg)
        self.assertEqual(trace, other)
        self.assertEqual(result["GB_local"]["order"], changed["GB_local"]["order"])
        self.assertEqual(result["GB_local"]["order"][:2], [0, 5])

    def test_all_methods_respect_budget(self):
        x, y, g = fixture()
        train = g != 0
        orders, _ = select(x[train, :4], y[train], g[train], k=3, methods=METHODS)
        for order in orders.values():
            self.assertEqual(len(order), 3)
            self.assertEqual(len(set(order)), 3)
            self.assertTrue(set(order) <= set(range(4)))

    def test_invalid_inputs(self):
        x, y, g = fixture()
        with self.assertRaises(ValueError):
            select(x, y, g)
        with self.assertRaises(ValueError):
            select(x, y, g % 2, k=9)
        x[g == 1, 0] = np.nan
        with self.assertRaises(ValueError):
            select(x, y, g % 2)

    def test_csv_allowlist_and_order(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "demo.csv"
            path.write_text("a,b,fold,label,ignored\n1,2,0,c,100\n", encoding="utf-8")
            x, _, _ = load_csv(path, ["b", "a"])
            self.assertEqual(x.tolist(), [[2, 1]])
            for cols in [["a", "label"], ["fold"], ["a", "a"], ["missing"]]:
                with self.assertRaises(ValueError):
                    load_csv(path, cols)


if __name__ == "__main__":
    unittest.main()
