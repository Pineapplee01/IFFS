"""Check every replay key against the immutable tables before producing a compact audit."""
import argparse
import csv
from collections import defaultdict
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "gb_feature_selection/verified/03_gb_local/results"


def read(path):
    with path.open(encoding="utf-8") as stream:
        yield from csv.DictReader(stream)


def index(path, extra=()):
    keys = ("dataset", "repeat", "fold", "method") + extra
    data = {}
    for row in read(path):
        key = tuple(row[k] for k in keys)
        if key in data:
            raise ValueError(f"Duplicate key {key}")
        data[key] = row
    return data


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(prepared, replay, refit):
    extra = ("k","model")
    scores = index(ARCHIVE/"review.csv", extra)
    frozen = index(ARCHIVE/"rf5.csv")
    orders = index(ARCHIVE/"orders5.csv")
    live = index(replay,extra)
    fixed = index(refit)
    if not (scores.keys()==live.keys() and frozen.keys()==fixed.keys()==orders.keys()
            and len(scores)==11760 and len(frozen)==4725):
        raise ValueError("Expected complete and unique replay, refit and reference keys")
    groups = defaultdict(lambda: {"review":[], "frozen":[], "traces":[], "sets":set()})
    for key,r in live.items():
        g = groups[key[:3]]
        ref = orders[key[:4]]["ids"].split(",")[:int(key[4])]
        if r["ids"].split(",") != ref:
            raise ValueError(f"Selection mismatch {key}")
        error = abs(float(r["f1_pct"])-float(scores[key]["F1"]))
        if not error < 1e-6:
            raise ValueError(f"Score mismatch {key}")
        g["review"].append(error)
        g["traces"].append(r["trace_verified"]=="True")
    for key,r in fixed.items():
        errors = [abs(float(r["f1_pct"])-float(frozen[key]["F1"]))]
        for metric in ("F1","acc","BA","FAR","atkrec"):
            errors.append(float(r[metric+"_error_pp"]))
        if not all(0 <= e < 1e-6 for e in errors):
            raise ValueError(f"Frozen RF mismatch {key}")
        group = groups[key[:3]]
        group["frozen"].append(max(errors))
        group["sets"].add(tuple(sorted(map(int, orders[key]["ids"].split(",")))))
    result = []
    for (dataset, repeat, fold), g in sorted(groups.items()):
        folder = prepared/dataset/("r"+repeat)
        card = json.loads((folder/"data_card.json").read_text(encoding="utf-8"))
        if (dataset, int(repeat), card["sha256"]) != (card["dataset"],card["repeat"],digest(folder/"folds.npz")):
            raise ValueError("Sample metadata mismatch")
        if len(g["review"])!=112 or len(g["frozen"])!=45:
            raise ValueError("Incomplete fold")
        result.append(dict(dataset=dataset, repeat=repeat, fold=fold, seed=card["seed"]+int(fold),
            sample_sha256=card["sha256"], original_arrays=card["verified_against_cache"],
            original_traces=all(g["traces"]), live_scores=len(g["review"]),
            max_live_error_pp=max(g["review"]), frozen_scores=len(g["frozen"]),
            distinct_rf_subsets=len(g["sets"]), max_frozen_error_pp=max(g["frozen"])))
    if len(result)!=105:
        raise ValueError("Incorrect fold count")
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("prepared","replay","refit"):
        p.add_argument(name,type=Path)
    p.add_argument("--out",required=True,type=Path)
    args=p.parse_args()
    rows=validate(args.prepared, args.replay, args.refit)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    with args.out.open("x",encoding="utf-8",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("Folds",len(rows),"RF subsets",sum(r["distinct_rf_subsets"] for r in rows))
    for k in ("max_live_error_pp", "max_frozen_error_pp"):
        print(k,max(r[k] for r in rows))


if __name__ == "__main__":
    main()
