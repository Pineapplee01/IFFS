"""Regression tests for the production import graph and historical reproducibility."""
import ctypes
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from gbfs.holdout import cohort, evaluation, ranking
from reproduction.sources import STUDIES, restore_sources
from scripts import safe_rank, safe_registry


class ProjectLayoutTests(unittest.TestCase):
    def test_main_workflow_without_research_scripts(self):
        subprocess.run([sys.executable, "-B", "-c",
            "import sys; from gbfs.holdout import evaluation, registry; "
            "assert not any(m.startswith(('scripts.', 'reports.')) for m in sys.modules)"],
            check=True, cwd=evaluation.PACKAGE.parent)

    def test_source_manifest(self):
        hashes = evaluation.source_hashes()
        for name in ("cohort.py", "ranking.py", "registry.py", "evaluation.py",
                     "conditional_counts.cpp"):
            self.assertIn("gbfs/holdout/" + name, hashes)
        self.assertEqual(evaluation.COUNTS_SOURCE.read_bytes(),
                         (evaluation.PACKAGE.parent / "scripts/safe_counts.cpp").read_bytes())

    def test_archived_protocols(self):
        with tempfile.TemporaryDirectory() as directory:
            for key in STUDIES:
                with self.subTest(study=key):
                    restore_sources(key, Path(directory) / key)

    def test_partition_and_encoding_parity(self):
        self.assertEqual(cohort.SOURCES, safe_registry.SOURCES)
        self.assertEqual(cohort.SEEDS, safe_registry.SEEDS)
        self.assertEqual(ranking.OPTIONS, safe_rank.OPTIONS)
        x = np.random.default_rng(7).normal(size=(5, 300))
        x[0] = np.arange(300) % 4
        x[1, ::7] = np.nan
        x[2] = 1
        for seed in cohort.SEEDS:
            def split(module):
                return module.allocate(np.arange(300) % 3, np.arange(300) // 3,
                                       [.7, .1, .2], np.random.default_rng(seed))
            ids = split(cohort)
            np.testing.assert_array_equal(ids, split(safe_registry))
            args = x, np.flatnonzero(ids == 0), ["Service", "a", "b", "c", "d"]
            actual, expected = ranking.encode(*args), safe_rank.encode(*args)
            for i in (0, 1):
                np.testing.assert_array_equal(actual[i], expected[i])
            self.assertEqual(actual[2:], expected[2:])

    @unittest.skipUnless((safe_registry.OUT / "counts.so").is_file(), "requires native counts")
    def test_native_rank_parity(self):
        lib = ctypes.CDLL(str((safe_registry.OUT / "counts.so").resolve()))
        lib.gains.restype = None
        y = np.arange(360) % 3
        q = np.random.default_rng(31).integers(0, 6, (17, len(y)), dtype=np.uint8)
        q[1] = q[0]
        for mode in ("MI", "CMIM"):
            args = q, y, mode, 12, lib
            self.assertEqual(ranking.rank(*args), safe_rank.rank(None, *args))
