"""Stream derived P1 records only. Raw arrays and split indices stay on a100."""
import argparse
import gzip
import json
from pathlib import Path
import sys


def snapshot(root, selections_only=False):
    files=['config.json','sampling_checks.json','*/*/sample.json','*/*/*/fit.json','*/*/*/picks_*.json']
    if not selections_only:
        files.extend(['done.json','*/*/links.json','*/*/*/eval/*.json'])
    records={}
    for part in files:
        for path in sorted(root.glob(part)):
            rec=json.loads(path.read_text(encoding='utf8'))
            if path.name=='fit.json':
                rec.pop('params',None)
            records[path.relative_to(root).as_posix()]=rec
    if 'sampling_checks.json' not in records or ('done.json' not in records and not selections_only):
        raise ValueError('Incomplete run or missing sampling audit')
    return gzip.compress(json.dumps(records,allow_nan=False).encode(),compresslevel=5,mtime=0)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('run',type=Path)
    parser.add_argument('--selection-only',action='store_true')
    args=parser.parse_args()
    sys.stdout.buffer.write(snapshot(args.run,args.selection_only))

