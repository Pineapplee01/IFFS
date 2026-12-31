"""Verify the curated evidence offline with the Python standard library."""
import argparse
import csv
import hashlib
import io
import itertools
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
VERIFIED = ROOT / "gb_feature_selection" / "verified"
TABLES = VERIFIED / "03_gb_local" / "results"
INDUSTRIAL = ("profile", "ton", "wustl", "edge", "farm")
DATASETS = INDUSTRIAL + ("cic", "unsw")
REVIEW = ("GB_local", "KM_local", "Blind_local", "MI6_split",
          "mRMR6_split", "JMI6_split", "CMIM6_split")


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        yield from csv.DictReader(handle)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def key(r):
    return r["dataset"], r["method"], int(r["repeat"]), int(r["fold"])


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, help="optional historical project for checksum checks")
    parser.add_argument("--write-frequency", action="store_true", help="regenerate selection_frequency.csv")
    args = parser.parse_args()
    manifest = list(rows(VERIFIED / "SOURCES.csv"))
    for r in manifest:
        require(digest(ROOT / r["path"]) == r["sha256"], r["path"])
        if args.original:
            require(digest(args.original / r["original"]) == r["original_sha256"], r["original"])

    fields = {(r["source"], int(r["position"])): r["field"]
              for r in rows(ROOT / "datasets" / "fields.csv")}
    require(len(fields) == 234, "Candidate field count")
    rf = {}
    for r in rows(TABLES / "rf5.csv"):
        k = key(r)
        require(k not in rf and 0 <= float(r["F1"]) <= 100, k)
        rf[k] = float(r["F1"])
    methods = {k[1] for k in rf}
    require(len(methods) == 45 and set(rf) == set(itertools.product(
        DATASETS, methods, range(5), range(3))), "Incomplete RF table")
    seen = set()
    counts = Counter()
    for r in rows(TABLES / "orders5.csv"):
        k = key(r)
        require(k in rf and k not in seen, k)
        seen.add(k)
        ids = [int(j) for j in r["ids"].split(",")]
        names = r["fields"].split("|")
        require(len(set(ids)) == len(ids) == 5 and
                [fields[k[0], j] for j in ids] == names, (k, ids, names))
        if k[1] == "GB_local":
            counts.update((k[0], j) for j in ids)
    require(seen == set(rf), "Missing orders")
    table = io.StringIO()
    writer = csv.writer(table, lineterminator="\n")
    writer.writerow(["dataset", "position", "field", "selected", "folds", "fraction"])
    for d, j in sorted(fields, key=lambda x: (x[0], -counts[x], x[1])):
        n = counts[d, j]
        writer.writerow([d, j, fields[d, j], n, 15, f"{n / 15:.6f}"])
    freq = TABLES / "selection_frequency.csv"
    if args.write_frequency:
        freq.write_bytes(table.getvalue().encode("utf-8"))
    require(freq.read_text(encoding="utf-8") == table.getvalue(), "Field frequency mismatch")

    review = {}
    for r in rows(TABLES / "review.csv"):
        k = key(r) + (int(r["k"]), r["model"])
        require(k not in review and 0 <= float(r["F1"]) <= 100, k)
        review[k] = float(r["F1"])
        if k[-2:] == (5, "RF"):
            require(abs(review[k] - rf[k[:4]]) < 1e-6, k)
    expected = itertools.product(DATASETS, REVIEW, range(5), range(3),
                                 range(2, 6), ("RF", "LR", "KNN", "XGB"))
    require(set(review) == set(expected), "Incomplete review table")

    sources = defaultdict(list)
    for model, records in [("RF", rf), ("Mean4", review)]:
        for k, score in records.items():
            sources[model, k[0], k[1]].append(score)
    checked = set()
    for r in rows(TABLES / "source.csv"):
        k = r["model"], r["dataset"], r["method"]
        if k in sources:
            require(k not in checked and math.isclose(mean(sources[k]), float(r["F1"]),
                                                       abs_tol=1e-6), k)
            checked.add(k)
    require(checked == set(sources), "Incomplete reference table")
    print(f"PASS  {len(manifest)} source files, {len(rf)} RF scores and orders, "
          f"{len(review)} review scores, {len(checked)} source means")
    for model, selected in [("RF", ("MI", "MI10", "CMIM10", "V1", "SplitMean", "Trust") + REVIEW),
                            ("Mean4", REVIEW)]:
        print(f"\n{model}  Industrial 5 | All 7  (Macro-F1 %)")
        for m in selected:
            values = [mean(sources[model, d, m]) for d in DATASETS]
            print(f"{m:15} {mean(values[:5]):8.3f}  {mean(values):8.3f}")


if __name__ == "__main__":
    main()
