"""Command-line interface. No network access and no overwriting of existing runs."""
import argparse
import json
from pathlib import Path
import time

from .datasets import SOURCES, rebuild
from .protocol import inputs, metadata, output_dir, run
from .reporting import export, render
from .simulation import mechanism

DEFAULTS = Path(__file__).resolve().parents[1] / "configs"


def parser():
    top = argparse.ArgumentParser(prog="gbfs", description=__doc__)
    sub = top.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare", help="Rebuild historical folds from checksummed raw files")
    p.add_argument("--raw-dir", required=True, type=Path)
    p.add_argument("--network-dir", type=Path)
    p.add_argument("--datasets", choices=SOURCES, nargs="+", required=True)
    p.add_argument("--repeats", choices=range(5), nargs="+", type=int, default=[0])
    p.add_argument("--original", type=Path, help="Optional old project to verify rebuilt arrays")
    p.add_argument("--out", required=True, type=Path)
    p = sub.add_parser("report", help="Rebuild HTML from verified files in a run directory")
    p.add_argument("run", type=Path)
    for command, config in (("demo","demo"), ("benchmark","industrial"), ("sweep","industrial"),
                            ("ablation","ablation"), ("mechanism","mechanism"), ("swap","swap")):
        p = sub.add_parser(command)
        p.add_argument("--config", type=Path, default=DEFAULTS / (config+".json"))
        p.add_argument("--out", type=Path)
        if command not in ("demo", "mechanism"):
            source = p.add_mutually_exclusive_group(required=True)
            source.add_argument("--csv", type=Path)
            source.add_argument("--prepared", type=Path)
            p.add_argument("--schema", type=Path, help="CSV config defining features, label, fold and normal_label")
            p.add_argument("--folds", type=int, nargs="+", choices=range(3))
            p.add_argument("--models", nargs="+", choices=("RF", "LR", "KNN", "XGB"))
            if command == "sweep":
                p.add_argument("--budgets", type=int, nargs="+", required=True)
    return top


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command == "prepare":
        for dataset in args.datasets:
            rebuild(dataset, args.raw_dir, args.network_dir, args.out, args.repeats, args.original)
        return
    if args.command == "report":
        render(args.run, args.run / "report.html")
        print(args.run / "report.html")
        return
    if args.out is not None and args.out.exists():
        raise FileExistsError(f"Choose a new run directory: {args.out}")
    started = time.perf_counter()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    meta = dict(command=args.command, **metadata())
    if args.command == "mechanism":
        card = dict(dataset="synthetic", generator="flow/xor", train=cfg["n"], test=4096)
        tables = dict(mechanism=mechanism(cfg))
    else:
        for name, key in (("folds","test_folds"),("budgets","budgets"),("models","models")):
            if getattr(args, name, None):
                cfg[key] = getattr(args, name)
        if "budgets" in cfg:
            cfg.pop("k", None)
        if "test_folds" in cfg:
            cfg.pop("test_fold", None)
        if getattr(args, "schema", None):
            if not args.csv:
                raise ValueError("--schema requires --csv")
            schema = json.loads(args.schema.read_text(encoding="utf-8"))
            cfg.update({k: schema[k] for k in ("features", "label", "fold", "normal_label") if k in schema})
        if getattr(args, "csv", None) and "features" not in cfg:
            raise ValueError("Supply a CSV feature allowlist using --schema or --config")
        data, fields, card = inputs(cfg, getattr(args, "csv", None), getattr(args, "prepared", None))
        if getattr(args, "prepared", None):
            if "features" in cfg and cfg["features"] != fields:
                raise ValueError("Conflicting feature order in config and prepared data")
            cfg["offset_seed"] = True
        if args.command == "swap" and ("GB_local" not in cfg["methods"] or cfg.get("k") != 5):
            raise ValueError("Swap requires GB_local, k=5 and a single budget")
        if "XGB" in cfg.get("models", []):
            import xgboost
            meta["xgboost"] = xgboost.__version__
        tables = run(cfg, data, fields, args.command == "swap")
    meta["compute_seconds"] = round(time.perf_counter()-started, 3)
    folder = output_dir(args.out)
    export(folder, cfg, card, meta, tables)
    if "metrics" in tables:
        for row in tables["comparison"]:
            print(f"{row['method']:18} k={row['k']} {row['model']:4} {row['macro_f1']:.6f}")
    print(folder / "report.html")
