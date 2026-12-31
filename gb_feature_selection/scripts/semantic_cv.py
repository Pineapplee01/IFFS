"""Published-field full-cohort CV. Reuse frozen groups, never the old candidate arrays."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from gbfs.balls import Grouping
from gbfs.information import conditional_entropy
from gbfs.reporting import assess
from gbfs.semantic import policy, parse, blocks, combine
from scripts.full_data import ROOT, OUT, SOURCES, file_hash
from scripts.industrial_cv3 import SEED, BUDGETS, OPTIONS


def rank(data, y, mode, seed, limit, prefix=()):
    names = list(data)
    chosen = list(prefix)
    trace = []
    zero = np.zeros(len(y), dtype=np.int64)
    def entropy(g):
        return conditional_entropy(y, g, int(y.max())+1)
    while len(chosen) < limit:
        group = zero
        if chosen and mode == 'joint':
            for j in chosen:
                group = combine(group, data[j][2])
        elif chosen and mode not in ('CMIM','MI'):
            z = np.column_stack([data[j][0] for j in chosen])
            kind = mode if mode in ('geometry','equal_m') else 'purity'
            group = Grouping(kind, OPTIONS, seed).fit(z,y).predict(z)
            if mode == 'random':
                group = np.random.default_rng(seed+len(chosen)).permutation(group)
        controls = [group]
        if chosen and mode not in ('joint','MI'):
            controls = [combine(group,data[j][2]) for j in chosen]
        base = [(g,entropy(g)) for g in controls]
        scores = {j: max(0., min(h-entropy(combine(g,data[j][2])) for g,h in base))
                  for j in names if j not in chosen}
        high = max(scores.values())
        tied = [j for j in scores if scores[j] >= high-1e-12]
        chosen.append(tied[0])
        trace.append(dict(field=tied[0],step=len(chosen),bits=float(high),ties=len(tied),
                          groups=int(group.max()+1),residual=entropy(group)))
    return chosen, trace


def cohort(ds, reference):
    file,n,nc,digest = SOURCES[ds]
    src = ROOT/file
    if file_hash(src) != digest:
        raise ValueError('Source changed. Review schema and folds.')
    roles = policy(ds,pd.read_csv(src,nrows=0).columns,reference)
    target = 'Attack_type' if ds=='Edge' else 'class1'
    df = pd.read_csv(src,usecols=[j for j,r in roles.items() if r=='candidate']+[target],
                     dtype=str,keep_default_na=False)
    labels = df.pop(target).str.strip()
    root = Path('runs/full3')/ds
    card = json.loads((root/'card.json').read_text())
    idx,g,y = [np.load(root/(j+'.npy')) for j in ('fold','g','y')]
    if not (card['sha256']==digest and len(df)==len(idx)==len(g)==n and
            set(idx)=={1,2,3} and len(card['labels'])==nc and
            np.array_equal(pd.Categorical(labels,categories=card['labels']).codes,y)):
        raise ValueError('Frozen fold source or label order mismatch')
    frame,missing = parse(df)
    return frame,roles,missing,idx,g,y,card['labels']


def run(ds, reference=False, audit_only=False, diagnostic=False):
    frame,roles,missing,idx,g,y,labels = cohort(ds,reference)
    assert len(frame.columns)==(46 if ds=="Edge" else 65)
    rows = []
    for fold in [1,2,3]:
        tr,te = np.flatnonzero(idx!=fold),np.flatnonzero(idx==fold)
        if np.intersect1d(g[tr],g[te]).size or any(len(np.unique(y[k]))!=len(labels) for k in (tr,te)):
            raise ValueError('Invalid group isolation or class coverage')
        data = blocks(frame,tr,te)
        audit = dict(roles=roles,missing=missing,train=len(tr),heldout=len(te),
                     constants=sorted(set(frame)-set(data)),reference=True,
                     dimensions={j:a.shape[1] for j,(a,b,q) in data.items()},
                     states={j:len(np.unique(q)) for j,(a,b,q) in data.items()})
        print(ds,fold,len(data),audit['constants'],flush=True)
        (OUT/f'{ds}_{fold}_audit.json').write_text(json.dumps(audit,indent=2))
        if audit_only:
            del data
            continue
        yt = y[tr]
        seed = SEED+fold
        rare = 1+np.argsort(np.bincount(yt)[1:],kind='stable')[:3]
        cache = {}
        prefix = []
        fixed_modes = ['fixed_V5','fixed_geometry','fixed_equal_m','fixed_random']
        modes = ['CMIM','MI'] + (['V5','geometry'] if diagnostic else ['joint','V5','geometry','equal_m','random','all'])
        for mode in modes + fixed_modes:
            fixed = mode.startswith('fixed_')
            budgets = [len(data)] if mode=='all' else ([5] if fixed or diagnostic else BUDGETS)
            order,trace = (list(data),[]) if mode=='all' else rank(
                data,yt,mode.removeprefix('fixed_'),seed,max(budgets),prefix if fixed else ())
            if mode == 'CMIM':
                prefix = order[:4]
            for k in budgets:
                key = tuple(sorted(order[:k]))
                if key not in cache:
                    rf = RandomForestClassifier(n_estimators=64,class_weight='balanced',random_state=seed,n_jobs=6)
                    rf.fit(np.column_stack([data[j][0] for j in key]),yt)
                    pred = rf.predict(np.column_stack([data[j][1] for j in key]))
                    cache[key] = assess(y[te],pred,labels,rare)[:2]
                scores,classes = cache[key]
                rows.append(dict(dataset=ds,fold=fold,method=mode,k=k,fields=order[:k],
                                 trace=trace[:k],classes=classes,**scores))
            print(ds,fold,mode,flush=True)
        del data
        (OUT/f'{ds}_scores.json').write_text(json.dumps(rows,allow_nan=False))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--edge-reference',action='store_true',default=True,help='Compatibility flag, now the default')
    parser.add_argument('--audit-only',action='store_true')
    parser.add_argument('--diagnostic',action='store_true')
    args = parser.parse_args()
    if OUT == Path('runs/full3') or any(p.name != 'run.log' for p in OUT.iterdir()):
        raise ValueError('Use run_a100.sh with a fresh output directory')
    results = [row for ds in SOURCES for row in run(ds,args.edge_reference,args.audit_only,args.diagnostic)]
    if results:
        scores = pd.DataFrame(results)
        scores['budget'] = scores.k.astype(str).where(scores.method!='all','all')
        summary = scores.groupby(['dataset','method','budget']).macro_f1.agg(['mean','std','count'])
        if not summary['count'].eq(3).all():
            raise ValueError('Incomplete fold coverage')
        summary.to_csv(OUT/'summary.csv')
