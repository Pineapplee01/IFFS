"""Check the released attribution tables offline with Python's standard library."""
import csv
import hashlib
import json
import statistics
from collections import defaultdict
from math import fsum, isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / 'verified'


def read(folder, name):
    with (ROOT / folder / name).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def key(row):
    return row['ds'], int(row['seed']), int(row['fold']), row['mode'], int(row['k'])


def check():
    if not __debug__:
        raise RuntimeError('Run without -O so validation checks are enabled')
    for folder, file, field in [('natural_full', 'audit.json', 'files'), ('safe_full', 'checks.json', 'hashes')]:
        manifest = json.loads((ROOT / folder / file).read_text(encoding='utf-8'))
        for name, digest in manifest[field].items():
            assert hashlib.sha256((ROOT / folder / name).read_bytes()).hexdigest() == digest, name
    summary = read('natural_full', 'explanations.csv')
    groups = defaultdict(list)
    for row in read('natural_full', 'contributions.csv'):
        groups[key(row)].append(row)
    traces = {(r['ds'], int(r['seed']), int(r['fold']), r['mode'], int(r['step'])): r
              for r in read('safe_full', 'traces.csv') if r['protocol'] == 'cv3'}
    expected = {(d,s,f,m,k) for d in ('Edge','X') for s in (42,123,2024,3407,7777)
                for f in (1,2,3) for m in ('CMIM','V5','geometry') for k in (5,8)}
    assert set(groups) == set(map(key, summary)) == expected and len(summary) == 180
    errors = []
    for item in summary:
        tag = key(item)
        block = groups[tag]
        n = int(item['train'])
        ref = traces[tag]
        assert ref['field'] == item['field']
        assert sum(int(b['support']) for b in block) == n
        assert sorted(int(b['group']) for b in block) == list(range(int(item['groups'])))
        amounts = []
        for b in block:
            assert int(b['support']) > 0
            value = int(b['support']) / n * (float(b['before']) - float(b['after']))
            assert value >= -1e-10 and abs(value - float(b['bits'])) < 1e-10
            assert abs(float(b['score']) - float(ref['score'])) < 1e-8
            amounts.append(value)
        err = max(abs(fsum(amounts) - float(x)) for x in (item['bits'], ref['score']))
        assert err < 1e-8, (tag, err)
        assert abs(max(amounts) - float(item['top_bits'])) < 1e-8
        assert sum(x > 1e-10 for x in amounts) == int(item['positive'])
        errors.append(err)
    print(f'PASS: {len(errors)} decisions, {sum(map(len,groups.values()))} groups, max error {max(errors):.4g} bits')
    for ds in ('Edge','X'):
        for m in ('CMIM','V5','geometry'):
            for k in (5,8):
                data=[r for r in summary if key(r)[0]==ds and key(r)[3:]==(m,k)]
                print(ds,m,k,'multi-group',sum(int(r['groups'])>1 for r in data),
                      'positive median',statistics.median(int(r['positive']) for r in data),
                      'top share median',round(statistics.median(float(r['top_share']) for r in data),4))


if __name__ == '__main__':
    check()
