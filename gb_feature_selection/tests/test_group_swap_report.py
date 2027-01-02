import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from scripts.group_swap_report import report


class SwapReportTests(unittest.TestCase):
    def test_prefix_stats_and_shared_evaluations(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds = root / 'X'
            (ds / 'eval').mkdir(parents=True)
            for fold in (1, 2):
                key = f'42_{fold}'
                for mode in ('CMIM', 'gb_gini:ball'):
                    trace = []
                    for step in range(1, 9):
                        m = 1 if step <= 5 else 9
                        t = dict(step=step, seconds=step, groups=m, h_y_g=1.)
                        if mode != 'CMIM' and step > 1:
                            t['stops'] = {'gini': m}
                        trace.append(t)
                    rank = dict(ds='X', key=key, ranker=mode, order=list(range(8)),
                                fields=list('abcdefgh'), trace=trace, reproduces_frozen=None)
                    (ds / (key + mode.replace(':', '-') + '_rank.json')).write_text(json.dumps(rank))
                for k in (5, 8):
                    tag = '-'.join(map(str, range(k)))
                    e = dict(cols=list(range(k)), labels=['N','A'], recall=[1., .5], macro_f1=fold/3,
                             rare_attack_macro_recall=.5, normal_far=0., attack_recall=.5,
                             balanced_accuracy=.75, worst_recall=.5, fit_seconds=1., predict_seconds=1., loss=.1)
                    (ds / 'eval' / f'{key}_{tag}.json').write_text(json.dumps(e))
            report(root, root)
            s = pd.read_csv(root / 'summary.csv').query("ranker == 'gb_gini:ball'").set_index('k')
            self.assertEqual(s.loc[5, 'median_seconds'], 15)
            self.assertEqual(s.loc[8, 'median_seconds'], 36)
            self.assertEqual(s.loc[5, 'single_frac'], 1)
            self.assertAlmostEqual(s.loc[8, 'single_frac'], 4/7)
            self.assertEqual(s.loc[8, 'last_groups'], 9)
            self.assertEqual(s.loc[5, 'same_as_CMIM'], 2)
            self.assertEqual(s.loc[5, 'vs_CMIM'], 0)
            self.assertEqual(pd.read_csv(root / 'traces.csv').stop_gini.sum(), 62)
