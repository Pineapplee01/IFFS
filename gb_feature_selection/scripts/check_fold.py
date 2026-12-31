"""Read an original local cache and check a historical fold, without writing to it."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

from gbfs.evaluation import benchmark
from gbfs.selector import LOCAL, SPLIT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("dataset", choices=("edge", "farm", "profile", "ton", "wustl", "cic", "unsw"))
    parser.add_argument("--repeat", type=int, choices=range(5), default=0)
    parser.add_argument("--fold", type=int, choices=range(3), default=0)
    parser.add_argument("--controls", action="store_true")
    args = parser.parse_args()
    d, i, f = args.dataset, args.repeat, args.fold
    branch = "suite" if d in ("edge", "farm") else "expanded"
    cache = args.project / branch / f"r{i + 1}" / "cache" / f"{d}.npz"
    original = args.project / "jointstudy" / "plans" / f"{d}-{i}-{f}.json"
    plan = json.loads(original.read_text(encoding="utf-8"))
    methods = LOCAL + SPLIT if args.controls else ("GB_local",)
    with np.load(cache, allow_pickle=False) as data:
        if data["fields"].tolist() != plan["fields"]:
            raise ValueError("Candidate list differs from the frozen plan")
        result, traces = benchmark(data["x"], data["y"], data["fold"], test_fold=f,
                                   seed=plan["seed"], k=5, methods=methods)
    table = Path(__file__).resolve().parents[1] / "verified/03_gb_local/results/rf5.csv"
    with table.open(encoding="utf-8") as handle:
        scores = {r["method"]: float(r["F1"]) for r in csv.DictReader(handle)
                  if (r["dataset"], int(r["repeat"]), int(r["fold"])) == (d, i, f)}
    for m, run in result.items():
        steps = plan["paths"]["own_" + m]
        if run["order"] != plan["orders"][m] or len(steps) != len(traces[m]):
            raise ValueError(f"{m} field order differs")
        for actual, old in zip(traces[m], steps):
            for key in ("pre", "short", "pick", "scores", "gain"):
                if not np.allclose(actual[key], old[key], atol=1e-10, rtol=0):
                    raise ValueError(f"{m} {key} differs at {actual['pre']}")
        score = 100 * run["macro_f1"]
        if abs(score - scores[m]) >= 1e-6:
            raise ValueError(f"{m} RF score differs")
        print(f"PASS {d} r{i} f{f} {m} {run['order']} {score:.6f}%")


if __name__ == "__main__":
    main()
