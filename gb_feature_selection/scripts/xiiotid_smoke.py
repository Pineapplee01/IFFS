"""Build a small reproducible integration fixture from the author's public X-IIoTID CSV.
Each chosen class contributes up to --per-class rows. This is a functional check,
not a benchmark split. Does not fetch data automatically or redistribute records.
"""
from __future__ import annotations
import argparse, json, sys, zipfile
from pathlib import Path
from contextlib import contextmanager
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from data_io import file_hash,prepare

CLASSES=('Normal','BruteForce','Generic_scanning','RDOS')
COLS=('Duration','Scr_bytes','Des_bytes','missed_bytes','is_syn_only','Is_SYN_ACK','is_pure_ack','is_with_payload','Scr_pkts','Scr_ip_bytes','Des_pkts','Des_ip_bytes','total_bytes','total_packet','paket_rate','byte_rate')
@contextmanager
def open_csv(path):
    if path.suffix.lower()=='.zip':
        with zipfile.ZipFile(path) as z:
            names=[n for n in z.namelist() if n.lower().endswith('.csv') and not n.startswith('__MACOSX/')]
            if len(names)!=1:raise ValueError('Expected the author archive with exactly one CSV, or pass the CSV itself.')
            with z.open(names[0]) as f:yield f
    else:
        with path.open('rb') as f:yield f
def numeric_fields(frame):
    """Parse the four boolean flags before coercing numeric missing values."""
    for c in COLS:
        values = frame[c]
        if c in ('is_syn_only', 'Is_SYN_ACK', 'is_pure_ack', 'is_with_payload'):
            values = values.astype('string').str.strip().str.upper().replace({'TRUE':'1','FALSE':'0'})
        frame[c] = pd.to_numeric(values, errors='coerce').replace([np.inf,-np.inf],np.nan)
        if not frame[c].notna().any():
            raise ValueError(f'No numeric values for {c}')

def build(src,out,n,seed):
    if n<30:raise ValueError('Choose at least 30 rows per class (600 recommended).')
    if out.exists() and any(out.iterdir()):raise FileExistsError(f'Output is not empty: {out}')
    out.mkdir(exist_ok=True,parents=True)
    rng=np.random.default_rng(seed);parts={};seen={c:0 for c in CLASSES}; offset=0
    with open_csv(src) as f:
        for b in pd.read_csv(f,usecols=[*COLS,'class1'],dtype=str,chunksize=40000):
            b['source_row']=np.arange(offset,offset+len(b));offset+=len(b);b['u']=rng.random(len(b))
            b['class1']=b.class1.str.strip()
            for cls in CLASSES:
                block=b[b.class1==cls]
                seen[cls]+=len(block)
                if len(block):
                    prev=parts.get(cls)
                    block=block if prev is None else pd.concat([prev,block],ignore_index=True)
                    parts[cls]=block.nsmallest(n,'u').copy()
    if set(parts)!=set(CLASSES):raise ValueError(f'Expected subtypes not found: counts={seen}')
    small=pd.concat(list(parts.values()),ignore_index=True).sort_values('source_row').reset_index(drop=True)
    # Never use raw source/destination IPs, target/alert columns or capture order as predictors.
    numeric_fields(small)
    x=small[list(COLS)].copy()
    # A grouping key for identical observed field patterns, NOT a real session identifier.
    small['vector_group']=pd.util.hash_pandas_object(x,index=False).map(lambda k:f'{k:016x}')
    csv=out/'source_sample.csv';small.drop(columns=['u']).to_csv(csv,index=False)
    m=prepare(csv,out/'bundle','class1','Normal',list(COLS),id_col='source_row',mode='group',seed=seed,group_col='vector_group')
    # A group split keeps identical vectors together, but a heavily duplicated class
    # can then land almost entirely in one role. On this fixture RDOS ends up at
    # 14.6% of train and 45.0% of test, so the test Macro-F1 is decided by whether
    # the forest recovers that single class. Warn instead of reporting a headline.
    roles=m['offline_class_counts']
    shares={r:{c:n/max(1,sum(v.values())) for c,n in v.items()} for r,v in roles.items()}
    shift={c:(shares['test'][c]/shares['train'][c] if shares['train'][c] else float('inf'))
           for c in shares['train']}
    skewed={str(c):round(s,2) for c,s in shift.items() if s>2 or s<.5}
    if skewed:
        print(f'WARNING: group split shifted class shares {skewed} (test/train). '
              'Test Macro-F1 will be dominated by the over-represented classes; '
              'do not report it as a method comparison.')
    recipe={'kind':'class-balanced real-data integration check; not paper benchmark','source':'https://www.kaggle.com/datasets/munaalhawawreh/xiiotid-iiot-intrusion-dataset','source_file':src.name,'source_sha256':file_hash(src),'rows_scanned':offset,'rows_selected':len(small),'target':'class1','available_counts':seen,'sample_counts':small.class1.value_counts().to_dict(),'seed':seed,'per_class_limit':n,'features':list(COLS),'group':'identical observed numeric feature pattern, not capture session','source_sha256_is_for':'ZIP or CSV file supplied','pandas_version':pd.__version__,'numpy_version':np.__version__,'prepared_sha256':m['bundle_sha256'],'class_share_shift_test_over_train':{str(c):round(s,3) for c,s in shift.items()}}
    (out/'recipe.json').write_text(json.dumps(recipe,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'rows_scanned':offset,'rows_selected':len(small),'roles':m['offline_class_counts'],'overlap':m['encoded_vector_match_train_fraction']},indent=2))
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--archive',type=Path,required=True,help='path to author ZIP or CSV');p.add_argument('--out',type=Path,required=True);p.add_argument('--per-class',type=int,default=600);p.add_argument('--seed',type=int,default=42);a=p.parse_args();build(a.archive,a.out,a.per_class,a.seed)
if __name__=='__main__':main()
