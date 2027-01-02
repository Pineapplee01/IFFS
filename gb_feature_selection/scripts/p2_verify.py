"""Check the P2 summaries directly against the derived snapshot (stdlib only)."""
import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev


def rows(folder, name):
    with (folder / (name + '.csv')).open(encoding='utf-8-sig', newline='') as stream:
        yield from csv.DictReader(stream)


def check(snapshot, folder):
    meta = json.loads((folder / 'checks.json').read_text(encoding='utf8'))
    assert hashlib.sha256(snapshot.read_bytes()).hexdigest() == meta['derived_sha256']
    with gzip.open(snapshot, 'rt', encoding='utf8') as src:
        data = json.load(src)
    assert meta['config'] == data['config.json'] and meta['done'] == data['done.json']
    assert not meta['config']['smoke']
    for name, n in meta['rows'].items():
        assert sum(1 for _ in rows(folder, name)) == n, name

    # Reconstruct all three nomination comparisons from the score arrays.
    pairs = {'fixed': ('fit', 'frozen'), 'independent': ('fit', 'rebuilt'),
             'partition': ('frozen', 'rebuilt')}
    counts = defaultdict(Counter)
    f1 = defaultdict(list)
    ds_effects = defaultdict(list)
    n_models = n_candidates = n_directions = 0
    for name, d in data.items():
        if not name.endswith(('/A.json', '/B.json')):
            continue
        n_directions += 1
        ds, p, seed = d['ds'], d['p'], d['seed']
        for k, case in d['cases'].items():
            for method, values in case['methods'].items():
                n_candidates += len(case['candidates'])
                tops = {}
                for stage in ('fit', 'frozen', 'rebuilt'):
                    v = values[stage]['gains']
                    best = max(v)
                    tops[stage] = [i for i, x in enumerate(v) if x >= best - 1e-10]
                assert values['selected'] == case['candidates'][tops['fit'][0]]
                for kind, (a, b) in pairs.items():
                    x, y = tops[a], tops[b]
                    hit = x[0] == y[0]
                    unique = len(x) == len(y) == 1
                    counts[ds, p, int(k), method, kind].update(
                        n=1, first_n=int(hit), unique=int(unique), unique_correct=int(hit and unique),
                        left_tied=int(len(x) > 1), right_tied=int(len(y) > 1),
                        left_zero=int(max(values[a]['gains']) <= 1e-10),
                        right_zero=int(max(values[b]['gains']) <= 1e-10))
        n_models += len(d['rf']['models'])
        for mode in ('raw', 'binned'):
            scores = {}
            for method in ('prefix', 'GB', 'joint', 'KM', 'Tree'):
                key = d['rf']['links'][method + '_' + mode]
                record = d['rf']['models'][key]
                case = d['cases']['8']
                selected = set(case['prefix'])
                if method != 'prefix':
                    selected.add(case['methods'][method]['selected'])
                assert set(record['columns']) == selected
                cm = record['cm']
                assert len(cm) == len(meta['config']['data'][ds]['labels'])
                values = []
                for i, row in enumerate(cm):
                    tp = row[i]
                    fp = sum(r[i] for r in cm) - tp
                    fn = sum(row) - tp
                    values.append(2 * tp / max(1, 2 * tp + fp + fn))
                scores[method] = mean(values)
                f1[ds, p, mode, method, seed].append(scores[method])
            ds_effects[ds, p, mode, seed].append(100 * (scores['GB'] - scores['joint']))

    assert n_models == meta['done']['rf_models'] and n_directions == meta['done']['directions']
    assert n_candidates == meta['rows']['candidates']
    for t in rows(folder, 'stability'):
        ident = (t['ds'], int(t['p']), int(t['k']), t['method'], t['comparison'])
        calc = counts.pop(ident)
        assert calc['n'] == 30
        for attr, val in calc.items():
            assert int(t[attr]) == val, (ident, attr)
    assert not counts

    def equal(x, y):
        if not math.isclose(float(x), float(y), abs_tol=1e-9, rel_tol=0):
            raise ValueError((x, y))

    seeds = meta['config']['seeds']
    assert all(len(v) == 6 for v in f1.values())
    for t in rows(folder, 'rf_summary'):
        key = (t['ds'], int(t['p']), t['mode'], t['method'])
        avg = [mean(f1[key + (s,)]) for s in seeds]
        equal(mean(avg), t['macro_f1'])
        equal(stdev(avg), t['macro_f1_sd'])
    effects = Counter()
    for t in rows(folder, 'contributions'):
        if t['protocol'] == 'P2':
            effects[t['ds'], int(t['p']), t['mode']] += float(t['effect'])
    for t in rows(folder, 'p1_p2'):
        for mode in ('raw', 'binned'):
            key = (t['ds'], int(t['p']), mode)
            delta = [mean(ds_effects[key + (s,)]) for s in seeds]
            equal(mean(delta), effects.pop(key))
            equal(mean(delta), t['d' if mode == 'raw' else 'd_binned'])
            if mode == 'raw':
                equal(stdev(delta), t['d_sd'])
                assert sum(x > 1e-10 for x in delta) == int(t['wins'])
                assert sum(x < -1e-10 for x in delta) == int(t['losses'])
    assert not effects
    print('Verified', n_directions, 'directions,', n_candidates, 'candidate rows,',
          n_models, 'models, all top ties, F1 means, paired deltas and class sums.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error('Verification requires assertions enabled')
    check(args.snapshot, args.folder)

