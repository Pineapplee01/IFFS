"""Legacy JSON interface. Pass --out to export the complete trace via gbfs."""
import argparse
import json
from pathlib import Path

from data_io import load_csv
from gbfs.evaluation import benchmark


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("--out", type=Path, help="Produce full CSV and HTML artifacts")
    args = parser.parse_args()
    if args.out:
        from gbfs.cli import main as cli
        return cli(["benchmark", "--csv", str(args.csv), "--config", str(args.config),
                    "--out", str(args.out)])
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    fields = cfg.pop("features")
    if not isinstance(fields, list) or not all(isinstance(f, str) for f in fields):
        parser.error("features must be an array of field names")
    data = load_csv(args.csv, fields, cfg.pop("label", "label"), cfg.pop("fold", "fold"))
    results, _ = benchmark(*data, **cfg)
    for item in results.values():
        item["fields"] = [fields[j] for j in item["order"]]
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
