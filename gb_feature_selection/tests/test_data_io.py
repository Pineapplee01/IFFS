import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from data_io import load_csv
from gbfs.datasets import draw, fold_groups, raw_paths, sample
from gbfs.protocol import inputs, overlap


class DataTest(unittest.TestCase):
    def test_groups_preserved_and_repeatable(self):
        g = np.repeat(np.arange(120), 2)
        y = np.arange(240) % 3
        a = fold_groups(g, y)
        np.testing.assert_array_equal(a, fold_groups(g,y))
        np.testing.assert_array_equal(a[::2], a[1::2])
        rows = sample(y, np.where(a==0)[0], 60, np.random.default_rng(42))
        self.assertEqual(len(np.unique(rows)),60)
        self.assertEqual(set(y[rows]),{0,1,2})
        self.assertEqual(overlap(np.array([[1],[2],[1]]), np.arange(3)), 1)

    def test_historical_draw(self):
        total = 24000
        data = dict(x=np.arange(total)[:,None], fields=np.array(["value"]), labels=np.array(["a","b"]),
                    y=np.arange(total)%2, rows=np.arange(total), fp=np.arange(total)//2)
        batch = draw(data,1)
        self.assertEqual(len(np.unique(batch["rows"])),18000)
        self.assertEqual(np.bincount(batch["fold"]).tolist(),[6000]*3)

    def test_bad_raw_file_rejected_before_parsing(self):
        with TemporaryDirectory() as tmp:
            (Path(tmp)/"ton.zip").write_bytes(b"invalid")
            with self.assertRaises(ValueError):
                raw_paths("ton",tmp)

    def test_csv_missing_infinite_negative_and_reserved(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"sample.csv"
            for value in ("inf","-1"):
                path.write_text(f"x,label,fold\n{value},a,0\n",encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_csv(path,["x"])
            path.write_text("x|z,label,fold\n1,a,0\n",encoding="utf-8")
            with self.assertRaises(ValueError):
                inputs(dict(features=["x|z"]),csv_file=path)
