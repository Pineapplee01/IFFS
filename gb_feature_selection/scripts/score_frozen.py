"""Refit RF80 on archived five-field sets. Never recomputes or tunes the field order."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from gbfs.datasets import SOURCES, SEEDS, sha256
from gbfs.evaluation import fit_predict
from gbfs.reporting import read_csv
from gbfs.validation import evaluate, prepare

DATA = Path(__file__).resolve().parents[1] / "verified/03_gb_local/results"


@lru_cache(None)
def evidence():
    def key(r):
        return r["dataset"],int(r["repeat"]),int(r["fold"]),r["method"]
    a = {key(r):r for r in read_csv(DATA/"orders5.csv")}
    b = {key(r):r for r in read_csv(DATA/"rf5.csv")}
    if a.keys() != b.keys() or len(a) != 4725:
        raise ValueError("Incomplete five-column evidence")
    return a,b


def refit(job):
    root,d,i,f = job
    orders, scores = evidence()
    folder = root/d/f"r{i}"
    card = json.loads((folder/"data_card.json").read_text(encoding="utf-8"))
    if (card["dataset"],card["repeat"],card["sha256"]) != (d,i,sha256(folder/"folds.npz")):
        raise ValueError("Prepared file or identity differs")
    with np.load(folder/"folds.npz", allow_pickle=False) as data:
        raw,y,fold = data["x"],data["y"],data["fold"]
        fields = data["fields"]
        norm = next(j for j,s in enumerate(data["labels"]) if s.lower() in ("normal","benign"))
    test = fold==f
    x,v = prepare(raw[~test],raw[test])
    c = int(y.max())+1
    cache, rows = {}, []
    with threadpool_limits(limits=1):
        for key, record in orders.items():
            if key[:3] != (d,i,f):
                continue
            order = list(map(int,record["ids"].split(",")))
            if len(set(order)) != 5 or fields[order].tolist() != record["fields"].split("|"):
                raise ValueError(("Field mismatch",key))
            cols = tuple(sorted(order))
            if cols not in cache:
                pred = fit_predict("RF", x, y[~test], v, cols, SEEDS[i]+f)
                cm = np.bincount(c*y[test]+pred,minlength=c*c).reshape(c,c)
                recall = cm.diagonal()/cm.sum(axis=1)
                stats = evaluate(cm)
                cache[cols] = dict(F1=stats["macro_f1"], acc=stats["accuracy"],
                    BA=stats["balanced_accuracy"], FAR=1-recall[norm], atkrec=np.delete(recall,norm).mean())
            errors = {name: abs(100*value-float(scores[key][name])) for name,value in cache[cols].items()}
            rows.append(dict(dataset=d,repeat=i,fold=f,method=key[-1],f1_pct=100*cache[cols]["F1"],
                             **{name+"_error_pp":error for name,error in errors.items()}))
    if len(rows)!=45:
        raise ValueError(job)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prepared", type=Path)
    p.add_argument("--datasets", nargs="+", choices=SOURCES, default=SOURCES)
    p.add_argument("--repeats", nargs="+", type=int, choices=range(5), default=range(5))
    p.add_argument("--folds", nargs="+", type=int, choices=range(3), default=range(3))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--out", type=Path, required=True)
    args=p.parse_args()
    jobs=[(args.prepared,d,i,f) for d in args.datasets for i in args.repeats for f in args.folds]
    args.out.parent.mkdir(parents=True,exist_ok=True)
    worst=0
    with args.out.open("x",encoding="utf-8",newline="") as file, ProcessPoolExecutor(args.workers) as pool:
        for n, rows in enumerate(pool.map(refit,jobs),1):
            if n==1:
                writer=csv.DictWriter(file,fieldnames=list(rows[0]),lineterminator="\n")
                writer.writeheader()
            writer.writerows(rows)
            file.flush()
            worst=max(worst,max(v for row in rows for k,v in row.items() if k.endswith("_error_pp")))
            if n%5==0 or n==len(jobs):
                print(f"RF80 refits {n}/{len(jobs)} folds, max error {worst:.3g} pp",flush=True)
    if not worst < 1e-6:
        raise ValueError(f"Check {args.out}: at least one metric exceeded tolerance")


if __name__ == "__main__":
    main()
