"""Public entry points. All write paths can be relative to the caller's working directory."""
from __future__ import annotations
import argparse, json, os, subprocess, sys
from pathlib import Path
import joblib, pandas as pd
from threadpoolctl import threadpool_limits
from .experiment import fit,evaluate,configuration,check_bundle
from .balls import BallTree
from .protocol import export_requests

ROOT=Path(__file__).resolve().parents[1]

def parser():
    p=argparse.ArgumentParser(prog="python -m gbfs",description="Multiclass granular-ball feature selection.")
    sub=p.add_subparsers(dest='cmd',required=True)
    for name in ('demo','fit','requests','grid'):
        c=sub.add_parser(name)
        c.add_argument('--data',default='data/demo')
        c.add_argument('--out',default='runs/demo' if name!='requests' else 'runs/fsnid_requests')
        c.add_argument('--config',default=str(ROOT/'configs/demo.json') if (ROOT/'configs/demo.json').exists() else None)
        if name in ('demo','fit'):
            c.add_argument('--fsnid-dir');c.add_argument('--sfs-gbc-dir')
        if name=='grid': c.add_argument('--budgets',type=int,nargs='+',default=[3,5,8])
    e=sub.add_parser('evaluate');e.add_argument('--data',required=True);e.add_argument('--run',required=True)
    f=sub.add_parser('predict');f.add_argument('--data',required=True);f.add_argument('--run',required=True)
    f.add_argument('--out',required=True);f.add_argument('--seed',type=int);f.add_argument('--method',default='gb_purity')
    source=f.add_mutually_exclusive_group()
    source.add_argument('--split',choices=('validation','test'))
    source.add_argument('--raw-csv',help='new, unlabeled raw rows, transformed using the training manifest')
    f.add_argument('--id-column',help='optional identifier column in --raw-csv, never a feature')
    m=sub.add_parser('mechanism');m.add_argument('--out',default='runs/mechanism');m.add_argument('--seeds',type=int,default=10)
    m.add_argument('--samples',type=int,default=4096)
    m.add_argument('--purity-mode',dest='purity_mode',choices=BallTree.MODES,default='gain')
    return p


def main(argv=None):
    a=parser().parse_args(argv)
    if a.cmd=='mechanism':
        from .simulation import run
        with threadpool_limits(limits=1): run(a.out,a.seeds,a.samples,a.purity_mode)
        return
    from data_io import load_bundle
    d=Path(a.data)
    if a.cmd=='demo' and (not d.exists() or not any(d.iterdir())):
        subprocess.run([sys.executable,str(ROOT/'data_io.py'),'demo','--out',str(d)], check=True)
    b=load_bundle(d)
    with threadpool_limits(limits=1):
        if a.cmd=='grid':
            root=Path(a.out);c=configuration(a.config)
            if len(set(a.budgets))!=len(a.budgets) or not all(1<=k<=len(b.feature_names) for k in a.budgets):
                raise ValueError('use distinct budgets between 1 and the feature count')
            if root.exists() and any(root.iterdir()):raise ValueError('grid output must be empty or new')
            frames=[]
            for k in a.budgets:
                sub=root/f'k_{k}';fit(b,{**c,'fallback_k':k},sub)
                frame=pd.read_csv(sub/'result.csv');frame.insert(0,'grid_k',k);frames.append(frame)
            pd.concat(frames,ignore_index=True).to_csv(root/'validation_curve.csv',index=False)
            print(f'Validation curves: {root}/validation_curve.csv');return
        if a.cmd in ('demo','fit','requests'):
            c=configuration(a.config)
            if a.cmd=='requests':
                export_requests(b,c,a.out);print(f"FSNID training subset requests: {a.out}");return
            fit(b,c,a.out,a.fsnid_dir,a.sfs_gbc_dir)
            if a.cmd=='demo':evaluate(b,a.out)
            print(f"Results: {Path(a.out)/'result.csv'}")
        elif a.cmd=='evaluate':
            evaluate(b,a.run);print(f"Frozen test metrics: {Path(a.run)/'result.csv'}")
        elif a.cmd=='predict':
            run=Path(a.run);meta=json.loads((run/'run_meta.json').read_text(encoding='utf-8'))
            check_bundle(b,meta)
            if a.split=='test' and not meta['test_evaluated']:
                raise ValueError('run evaluate on the frozen models first, then export test predictions')
            which=a.seed if a.seed is not None else meta['config']['seeds'][0]
            found=[m for m in meta['models'] if m['seed']==which and m['method']==a.method]
            if len(found)!=1: raise ValueError(f'No model for method={a.method}, seed={which}')
            m=found[0];model=joblib.load(run/m['file'])
            if a.raw_csv:
                from data_io import transform_unlabeled_csv
                x,ids=transform_unlabeled_csv(a.data,a.raw_csv,id_column=a.id_column)
            else:
                x,ids=(b.X_test,b.test_ids) if a.split=='test' else (b.X_val,b.val_ids)
            y=model.predict(x[:,m['indices']]); est=model.predict_proba(x[:,m['indices']])
            rows=pd.DataFrame({'row_id':ids,'prediction':[b.class_names[i] for i in y]})
            for jj,idx in enumerate(model.classes_): rows['prob_'+b.class_names[idx]]=est[:,jj]
            p=Path(a.out);p.parent.mkdir(parents=True,exist_ok=True);rows.to_csv(p,index=False)
            print(f"Predictions: {p}")

if __name__=='__main__':main()
