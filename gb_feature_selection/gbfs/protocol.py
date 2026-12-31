"""Reproducible data input, fold metadata and immutable run directories."""
from datetime import datetime, timezone
from pathlib import Path
from importlib.metadata import version
import json
import platform

import numpy as np
from threadpoolctl import threadpool_limits

from data_io import load_csv
from .datasets import SEEDS, sha256
from .evaluation import grid
from .information import discretize, mi
from .simulation import FIELDS, fixture
from .validation import prepare


def output_dir(dest):
    if dest is None:
        dest = Path("outputs") / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=False)
    return dest


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def metadata():
    info = {"time_utc": datetime.now(timezone.utc).isoformat(), "python": platform.python_version()}
    for p in ("numpy", "scikit-learn", "scipy", "pandas", "threadpoolctl"):
        info[p] = version(p)
    return info


def inputs(cfg, csv_file=None, prepared=None):
    if csv_file:
        fields = cfg["features"]
        if not isinstance(fields, list) or not all(isinstance(f, str) for f in fields):
            raise ValueError("features must be an explicit array of field names")
        data = load_csv(csv_file, fields, cfg.get("label", "label"), cfg.get("fold", "fold"))
        card = dict(dataset="csv", sha256=sha256(csv_file))
    elif prepared:
        folder = Path(prepared)
        card = json.loads((folder / "data_card.json").read_text(encoding="utf-8"))
        path = folder / "folds.npz"
        if sha256(path) != card["sha256"] or card["seed"] != SEEDS[card["repeat"]]:
            raise ValueError("Prepared data digest or seed differs")
        with np.load(path, allow_pickle=False) as d:
            fields = d["fields"].tolist()
            if fields != card["fields"] or d["labels"].tolist() != card["labels"]:
                raise ValueError("Field or label order differs from card")
            # Keep the original integer label ordering for all detectors.
            data = d["x"], d["y"], d["fold"]
            normal = next(i for i, name in enumerate(card["labels"])
                          if name.lower() in ("normal", "benign"))
            cfg["normal_label"] = normal
            cfg["seed"] = card["seed"]
    else:
        fields = list(FIELDS)
        data = fixture(cfg["seed"])
        card = dict(dataset="synthetic", generator="basic", seed=cfg["seed"])
        cfg["normal_label"] = 0
    if any("|" in name for name in fields):
        raise ValueError("Field names cannot contain the reserved separator |")
    x, y, folds = data
    card.update(fields=fields, rows=len(y), missing=int(np.isnan(x).sum()),
                classes=np.unique(y).tolist(), fold_class_counts=[
                    [int(((folds == f) & (y == label)).sum()) for label in np.unique(y)]
                    for f in range(3)])
    # Diagnostics only. Externally supplied groups are not silently reassigned.
    card["duplicate_vectors_across_folds"] = overlap(x, folds)
    return data, fields, card


def overlap(x, folds):
    import pandas as pd
    identifiers = pd.util.hash_pandas_object(pd.DataFrame(x), index=False)
    return int((pd.Series(folds).groupby(identifiers).nunique() > 1).sum())


def run(cfg, data, fields, swap=False):
    x, y, groups = data
    records = {key: [] for key in ("metrics", "selected_features", "candidate_scores",
                                    "selection_trajectory", "validation_scores", "exchange")}
    budgets = cfg.get("budgets") or [cfg["k"]]
    folds = cfg.get("test_folds", [cfg.get("test_fold", 0)])
    if not folds or len(set(folds)) != len(folds):
        raise ValueError("Expected a nonempty list of distinct test folds")
    for fold in folds:
        seed = int(cfg["seed"]) + fold if cfg.get("offset_seed", False) else int(cfg["seed"])
        with threadpool_limits(limits=1):
            results, traces, swaps = grid(x, y, groups, test_fold=fold, seed=seed,
                budgets=budgets, methods=cfg["methods"], models=cfg.get("models", ["RF"]),
                normal_label=cfg.get("normal_label"), swap=swap)
        common = dict(fold=fold, seed=seed)
        emitted = set()
        for item in results:
            order = item.pop("order")
            records["metrics"].append(dict(**common, **item))
            method, k = item["method"], item["k"]
            if (method, k) not in emitted:
                emitted.add((method, k))
                records["selected_features"].append(dict(**common, method=method, k=k,
                    ids=",".join(map(str, order)), fields="|".join(fields[j] for j in order)))
        train = groups != fold
        z = discretize(prepare(x[train], x[train][:1])[0])
        target = np.unique(y[train], return_inverse=True)[1]
        base = [float(mi(col, target)) for col in z.T]
        for method, steps in traces.items():
            first = dict(pre=[], gain=base, short=[], pick=int(np.argmax(base)), counts=[], scores=[])
            for step in [first] + steps:
                pre, pick = step["pre"], step["pick"]
                meta = dict(**common, method=method, step=len(pre)+1)
                records["selection_trajectory"].append(dict(**meta, prefix="|".join(fields[j] for j in pre),
                    winner=fields[pick], score=step["gain"][pick],
                    regions="|".join(map(str, step["counts"])),
                    shortlist="|".join(fields[j] for j in step["short"])))
                for j, score in enumerate(step["gain"]):
                    if j not in pre:
                        records["candidate_scores"].append(dict(**meta, field=fields[j], global_mi=base[j],
                            screening_score=score, shortlisted=j in step["short"], selected=j == pick))
                for j, scores in zip(step["short"], step["scores"], strict=True):
                    records["validation_scores"].append(dict(**meta, field=fields[j], et0=scores[0],
                        lr0=scores[1], et1=scores[2], lr1=scores[3], mean=float(np.mean(scores)),
                        selected=j == pick))
        for row in swaps:
            records["exchange"].append(dict(**common, **row,
                old_field=fields[row["removed"]], new_field=fields[row["added"]]))
    return records
