import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np

from gbfs.cli import main
from gbfs.evaluation import grid
from gbfs.reporting import read_csv
from gbfs.simulation import fixture


class ProtocolTest(unittest.TestCase):
    def test_minimal_budget_and_detector_count(self):
        x,y,g = fixture()
        rows,_,_ = grid(x,y,g,test_fold=0,seed=17,budgets=[1,2],methods=["MI"],
                        models=["RF","LR","KNN"],normal_label=0)
        self.assertEqual(len(rows),6)
        self.assertTrue(all(0 <= r["far"] <= 1 and 0 <= r["attack_recall"] <= 1 for r in rows))

    def test_invalid_grid(self):
        x,y,g = fixture()
        for k in ([], [1,1], [0], [10]):
            with self.assertRaises(ValueError):
                grid(x,y,g,test_fold=0,seed=0,budgets=k,methods=["MI"])

    def test_cli_export_and_rebuild(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            folder = Path(tmp)/"demo"
            args = ["demo","--out",str(folder)]
            main(args)
            self.assertEqual(len(read_csv(folder/"metrics.csv")),5)
            scores = read_csv(folder/"validation_scores.csv")
            self.assertTrue(scores)
            winners = [r for r in scores if r["selected"]=="True" and r["method"]=="GB_local"]
            self.assertEqual(len(winners),2)
            html = (folder/"report.html").read_bytes()
            main(["report",str(folder)])
            self.assertEqual((folder/"report.html").read_bytes(),html)
            with self.assertRaises(FileExistsError):
                main(args)
            (folder/"comparison.csv").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                main(["report",str(folder)])
