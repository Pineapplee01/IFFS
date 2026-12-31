"""Compare fresh train-only paths and outer scores with the frozen tables."""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from gbfs.datasets import SOURCES, SEEDS, sha256
from gbfs.evaluation import MODELS, grid
from gbfs.selector import LOCAL, SPLIT

TABLES = Path(__file__).resolve().parents[1] / "verified/03_gb_local/results"


@lru_cache(None)
def archived():
    keys = ("dataset", "repeat", "fold", "method")
    def read(name, extra, value):
        with (TABLES / name).open(encoding="utf-8") as f:
            return {tuple(r[k] for k in keys + extra): r[value] for r in csv.DictReader(f)}
    return read("orders5.csv", (), "ids"), read("review.csv", ("k", "model"), "F1")


def replay(job):
    root, original, dataset, i, fold, methods, models, budgets = job
    folder = root / dataset / f"r{i}"
    path = folder / "folds.npz"
    card = json.loads((folder / "data_card.json").read_text())
    if (card["dataset"], card["repeat"], card["sha256"]) != (dataset, i, sha256(path)):
        raise ValueError(f"Invalid cache {dataset} r{i}")
    plan = None
    if original:
        plan = json.loads((original / "jointstudy/plans" / f"{dataset}-{i}-{fold}.json").read_text())
    orders, scores = archived()
    with np.load(path, allow_pickle=False) as data, threadpool_limits(limits=1):
        if plan and data["fields"].tolist() != plan["fields"]:
            raise ValueError("Field list mismatch")
        results, traces, _ = grid(data["x"], data["y"], data["fold"], test_fold=fold,
                                  seed=SEEDS[i]+fold, budgets=budgets, methods=methods, models=models)
    for method in methods:
        if plan:
            steps = plan["paths"]["own_"+method]
            for live, ref in zip(traces[method], steps, strict=True):
                for key in ("pre", "short", "pick", "scores", "gain"):
                    np.testing.assert_allclose(live[key], ref[key], rtol=0, atol=1e-10,
                                               err_msg=f"{dataset} r{i} f{fold} {method} {key}")
    output = []
    for r in results:
        key = (dataset, str(i), str(fold), r["method"])
        expected = float(scores[key+(str(r["k"]), r["model"])])
        obtained = 100 * r["macro_f1"]
        ref_order = list(map(int, orders[key].split(",")))[:r["k"]]
        if r["order"] != ref_order or abs(expected-obtained) >= 1e-6:
            raise ValueError((key, r, ref_order, expected))
        output.append(dict(dataset=dataset, repeat=i, fold=fold, method=r["method"],
                           k=r["k"], model=r["model"], ids=",".join(map(str, r["order"])),
                           f1_pct=obtained, expected_pct=expected, error_pp=abs(expected-obtained),
                           trace_verified=bool(plan)))
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prepared", type=Path)
    p.add_argument("--original", type=Path)
    p.add_argument("--datasets", nargs="+", choices=SOURCES, default=SOURCES)
    p.add_argument("--repeats", nargs="+", type=int, choices=range(5), default=range(5))
    p.add_argument("--folds", nargs="+", type=int, choices=range(3), default=range(3))
    p.add_argument("--models", nargs="+", choices=MODELS, default=["RF"])
    p.add_argument("--budgets", nargs="+", type=int, choices=range(2, 6), default=[5])
    p.add_argument("--controls", action="store_true")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    methods = LOCAL + SPLIT if args.controls else ("GB_local",)
    jobs = [(args.prepared, args.original, d, i, f, methods, args.models, args.budgets)
            for d in args.datasets for i in args.repeats for f in args.folds]
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x", newline="", encoding="utf-8") as file, ProcessPoolExecutor(args.workers) as pool:
        for n, group in enumerate(pool.map(replay, jobs), 1):
            if n == 1:
                writer = csv.DictWriter(file, fieldnames=list(group[0]), lineterminator="\n")
                writer.writeheader()
            writer.writerows(group)
            file.flush()
            if n % 5 == 0 or n == len(jobs):
                print(f"Verified {n}/{len(jobs)} folds", flush=True)


if __name__ == "__main__":
    main()
