"""Decompose the fifth-step V5 ties on the original three Edge folds."""
from scripts.industrial_cv3 import edge, COLS, folds, transform, global_bins, Grouping, OPTIONS, SEED
from gbfs.information import conditional_entropy
import pandas as pd
import numpy as np
from pathlib import Path
import argparse


def probe(root):
    x,y,g,meta = edge()
    assert meta['classes'][0]!='Normal'
    target = np.array(meta['classes'])[y]
    labels = ['Normal']+sorted(set(target)-{'Normal'})
    y = np.array([labels.index(v) for v in target])
    s = pd.read_csv(root/'scores.csv').query("dataset=='Edge-IIoTset' and method=='V5' and k==5")
    split = pd.read_csv(root/'splits.csv').query("dataset=='Edge-IIoTset'")
    rows = []
    for i,(tr,te) in enumerate(folds(x,y,g),1):
        assert sorted(split[split.fold==i].sample_index)==list(te)
        A,_ = transform(x,tr,te)
        codes = global_bins(A)
        p = [COLS.index(j) for j in s[s.fold==i].fields.item().split('|')[:4]]
        group = Grouping('purity',OPTIONS,SEED+i).fit(A[:,p],y[tr]).predict(A[:,p])
        def entropy(v):
            return conditional_entropy(y[tr],v,len(labels))
        for j,code in enumerate(codes.T):
            if j in p:
                continue
            raw = entropy(group)-entropy(10*group+code)
            gains = []
            for k in p:
                u = 10*group+codes[:,k]
                gains.append(entropy(u)-entropy(10*u+code))
            assert abs(min(gains))<1e-12
            rows.append(dict(fold=i,field=COLS[j],unique_values=len(np.unique(A[:,j])),
                             bins=len(np.unique(code)),raw_bits=raw,min_bits=min(gains),
                             zero_controls='|'.join(COLS[k] for k,v in zip(p,gains) if abs(v)<1e-12)))
    df = pd.DataFrame(rows)
    df.to_csv(root/'edge_probe.csv',index=False,mode='x')
    print(df.groupby('field')[['unique_values','bins','raw_bits','min_bits']].mean())


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=Path('verified/industrial_cv3'))
    probe(p.parse_args().out)
