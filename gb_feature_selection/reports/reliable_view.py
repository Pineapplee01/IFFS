"""Build a self-contained Chinese browser for the paired explanation experiments."""
from pathlib import Path
import json
import sys
import pandas as pd


def build(p):
    summary = pd.read_csv(p/'primary_summary.csv')
    trials = pd.read_csv(p/'paired.csv')
    balls = pd.read_csv(p/'balls.csv')
    profiles = json.loads((p/'profiles.json').read_text())
    probes = json.loads((p/'top.json').read_text())
    payload = dict(summary=json.loads(summary.to_json(orient='records')),
                   trials=json.loads(trials[trials.k==5].to_json(orient='records')),
                   profiles=profiles,probes=probes,balls={})
    for key,g in balls.groupby(['dataset','task','method','seed']):
        payload['balls']['_'.join(map(str,key))] = json.loads(
            g[['ball','train','test','weight','test_bits','effective']].to_json(orient='values'))
    template = Path(__file__).with_suffix('.html').read_text(encoding='utf8')
    (p/'explore.html').write_text(template.replace('__CONTENT__',json.dumps(payload,ensure_ascii=False)),
                                 encoding='utf8')


if __name__=='__main__':
    build(Path(sys.argv[1]))
