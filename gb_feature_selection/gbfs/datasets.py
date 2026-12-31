"""Rebuild the seven historical 3-fold samples from local source files.

Original readers: prepare.py, v2/ton.py, benchmark/data.py, suite/{farm,data}.py.
The catalogue provides order, filename and digest. No network I/O.
"""
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CATALOG = Path(os.environ.get("IFFS_CATALOG", ROOT / "datasets"))
SEEDS = (17101, 17203, 17303, 17401, 17509)
SOURCES = ("ton", "profile", "edge", "farm", "wustl", "unsw", "cic")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def records(name):
    with (CATALOG / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def raw_paths(dataset, raw, network=None):
    base = Path(raw)
    if network and dataset in ("unsw", "cic"):
        base = Path(network) / ("UNSW-NB15/raw" if dataset == "unsw"
                                else "CIC-IDS2017/raw/MachineLearningCVE")
    files = []
    for row in records("sources.csv"):
        if row["dataset"] == dataset:
            p = base / row["filename"]
            if p.stat().st_size != int(row["bytes"]) or sha256(p) != row["sha256"]:
                raise ValueError(f"Source differs from the historical file: {p.name}")
            files.append(p)
    if not files:
        raise ValueError("Unknown dataset")
    return files


def ton(path):
    raw = ["duration", "src_bytes", "dst_bytes", "missed_bytes", "src_pkts",
           "src_ip_bytes", "dst_pkts", "dst_ip_bytes"]
    d = pd.read_csv(path, usecols=raw + ["type"])
    labels = d.pop("type")
    d = d[raw].astype(float)
    d["packets"] = d.src_pkts + d.dst_pkts
    d["ip_bytes"] = d.src_ip_bytes + d.dst_ip_bytes
    for field, num, den in (
        ("packet_rate", "packets", "duration"), ("ip_byte_rate", "ip_bytes", "duration"),
        ("src_packet_share", "src_pkts", "packets"), ("src_ip_byte_share", "src_ip_bytes", "ip_bytes"),
        ("src_mean_size", "src_ip_bytes", "src_pkts"), ("dst_mean_size", "dst_ip_bytes", "dst_pkts")
    ):
        d[field] = d[num].div(d[den].where(d[den] > 0)).fillna(0.)
    return d, labels


def read_source(dataset, paths):
    fields = [r["field"] for r in records("fields.csv") if r["source"] == dataset]
    if dataset == "ton":
        frame, target = ton(paths[0])
    else:
        label = {"edge": "Attack_type", "farm": "traffic", "profile": "class2",
                 "wustl": "Traffic", "unsw": "attack_cat", "cic": "Label"}[dataset]
        options = {"low_memory": False}
        if dataset == "profile":
            options["usecols"] = [0, 1, *range(8, 24), *range(25, 33), 66]
        if dataset in ("edge", "farm"):
            options["usecols"] = fields + [label]
        if dataset == "farm":
            options["na_values"] = ["-"]
        if dataset == "cic":
            options.update(encoding="cp1252", encoding_errors="replace")
        if dataset == "unsw":
            options.clear()
        frames = []
        for path in paths:
            part = pd.read_csv(path, **options)
            if dataset == "cic":
                part.columns = part.columns.str.strip()
            frames.append(part.loc[:, fields + [label]])
        frame = pd.concat(frames, ignore_index=True)
        del frames, part
        target = frame.pop(label)
        if target.isna().any():
            raise ValueError("Missing labels")
        if dataset in ("cic", "unsw", "wustl"):
            target = target.astype(str).str.strip().str.replace("ï¿½", "-", regex=False)
        frame = frame.apply(pd.to_numeric, errors="coerce")
        frame.replace([np.inf, -np.inf], np.nan, inplace=True)
        if dataset in ("cic", "unsw", "farm", "wustl"):
            frame = frame.mask(frame < 0)
        if dataset in ("farm", "edge"):
            vectors = pd.util.hash_pandas_object(frame, index=False)
            support = vectors.groupby(target).nunique()
            keep = target.isin(support.index[support >= 3])
            frame, target = frame.loc[keep], target.loc[keep]
    if fields != list(frame.columns):
        raise ValueError("Candidate dictionary mismatch")
    y, labels = pd.factorize(target, sort=True)
    x = frame.to_numpy(dtype=float, copy=True)
    if np.nanmin(x) < 0 or np.isinf(x).any() or y.min() < 0:
        raise ValueError("Invalid measurements or labels")
    x[x == 0] = 0.0
    fp = pd.factorize(pd.util.hash_pandas_object(pd.DataFrame(x), index=False))[0]
    return dict(x=x, y=y, fields=np.asarray(fields), labels=labels.to_numpy(dtype=str),
                rows=frame.index.to_numpy(), fp=fp)


def fold_groups(group, y):
    """Assign entire vectors, processing classes with the fewest groups first."""
    c = y.max() + 1
    counts = np.bincount(group*c+y, minlength=(group.max()+1)*c).reshape(-1, c)
    assigned = np.full(len(counts), -1)
    totals = np.zeros((3, c))
    rng = np.random.default_rng(42)
    for j in np.argsort((counts > 0).sum(0)):
        ids = rng.permutation(np.where((counts[:, j] > 0) & (assigned < 0))[0])
        for g in ids[np.argsort(-counts[ids, j], kind="stable")]:
            f = totals[:, j].argmin()
            assigned[g] = f
            totals[f] += counts[g]
    if (assigned < 0).any() or (totals == 0).any():
        raise ValueError("Insufficient distinct groups per class")
    return assigned[group]


def sample(y, idx, count, rng):
    support = np.bincount(y[idx])
    quota = np.minimum(15, support)
    if count > len(idx) or count < quota.sum():
        raise ValueError("Infeasible stratified quota")
    rem = support - quota
    ideal = rem * ((count - quota.sum()) / max(1, rem.sum()))
    quota += ideal.astype(int)
    quota[np.argsort(-(ideal % 1))[:count-quota.sum()]] += 1
    keep = np.concatenate([rng.choice(idx[y[idx] == i], n, replace=False)
                           for i, n in enumerate(quota)])
    return rng.permutation(keep)


def draw(data, repeat):
    rng = np.random.default_rng(SEEDS[repeat])
    fp, y = data["fp"], data["y"]
    fold = fold_groups(rng.permutation(fp.max()+1)[fp] if repeat else fp, y)
    ix = np.concatenate([sample(y, np.flatnonzero(fold == f), 6000, rng) for f in range(3)])
    result = {k: a if k in ("fields", "labels") else a[ix] for k, a in data.items()}
    result["fold"] = fold[ix]
    if len(np.unique(fp[ix])) != len(np.unique(np.c_[fp[ix], fold[ix]], axis=0)):
        raise ValueError("Vector overlap between folds")
    if len(np.unique(result["rows"])) != 18000:
        raise ValueError("Repeated source rows")
    return result


def original_cache(project, dataset, repeat):
    folder = "suite" if dataset in ("edge", "farm") else "expanded"
    return Path(project) / folder / f"r{repeat+1}" / "cache" / f"{dataset}.npz"


def rebuild(dataset, raw, network, out, repeats, original=None):
    for i in repeats:
        if (Path(out) / dataset / f"r{i}").exists():
            raise FileExistsError(f"Output for {dataset} r{i} exists")
    paths = raw_paths(dataset, raw, network)
    data = read_source(dataset, paths)
    for i in repeats:
        batch = draw(data, i)
        if original:
            with np.load(original_cache(original, dataset, i), allow_pickle=False) as ref:
                for key, arr in batch.items():
                    np.testing.assert_array_equal(arr, ref[key], err_msg=f"{dataset} r{i} {key}")
        folder = Path(out) / dataset / f"r{i}"
        folder.mkdir(parents=True, exist_ok=False)
        file = folder / "folds.npz"
        np.savez(file, **batch)
        meta = dict(dataset=dataset, repeat=i, seed=SEEDS[i], source_rows=len(data["y"]),
                    sha256=sha256(file), sources=[r["sha256"] for r in records("sources.csv")
                                                 if r["dataset"] == dataset],
                    verified_against_cache=bool(original), fields=batch["fields"].tolist(),
                    labels=batch["labels"].tolist(), fold_class_counts=[
                        np.bincount(batch["y"][batch["fold"] == f]).tolist() for f in range(3)])
        (folder / "data_card.json").write_text(json.dumps(meta, indent=2)+"\n", encoding="utf-8")
        print(f"Prepared {dataset} r{i}, 18000 rows, matched cache={bool(original)}", flush=True)
