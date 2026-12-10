"""Identical training subsets and a declared feature budget for every selector."""
from __future__ import annotations
import hashlib, json
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split


def fit_rows(y, ratio, seed):
    if not 0 < ratio <= 1: raise ValueError("train_fraction must be in (0,1]")
    ix = np.arange(len(y))
    if ratio < 1:
        ix,_ = train_test_split(ix, train_size=ratio, random_state=seed, stratify=y)
    return np.sort(ix)


def ids_hash(ids):
    return hashlib.sha256(json.dumps([str(i) for i in ids], ensure_ascii=False,
                            separators=(',',':')).encode('utf-8')).hexdigest()


def descriptor(bundle, idx, seed):
    return dict(seed=int(seed), dataset_fingerprint=bundle.fingerprint,
                fit_ids_sha256=ids_hash(bundle.train_ids[idx]),
                task="multiclass", class_names=list(bundle.class_names))


def load_fsnid(directory, request, names):
    """Validate metadata and feature names; this does not prove upstream data isolation."""
    path = Path(directory)/f"seed_{request['seed']}.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    for key,val in request.items():
        if doc.get(key) != val: raise ValueError(f"{path}: incompatible {key}")
    if not isinstance(doc.get("implementation"), str) or not doc["implementation"].strip():
        raise ValueError("FSNID manifest requires original implementation version/commit")
    chosen = doc.get("selected_features")
    if not isinstance(chosen,list) or not chosen or len(set(chosen))!=len(chosen):
        raise ValueError("selected_features must be a nonempty unique list")
    missing = set(chosen)-set(names)
    if missing: raise ValueError(f"unknown features: {missing}")
    return [list(names).index(f) for f in chosen], doc


def export_requests(bundle, cfg, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    for seed in cfg['seeds']:
        idx=fit_rows(bundle.y_train,cfg['train_fraction'],seed)
        req=descriptor(bundle,idx,seed)
        # Original IDs also exported to avoid row-order assumptions in an upstream reproduction.
        (out/f"fit_ids_{seed}.json").write_text(json.dumps(
            list(map(str,bundle.train_ids[idx])),ensure_ascii=False),encoding='utf-8')
        req.update(implementation="",selected_features=[])
        (out/f"seed_{seed}.template.json").write_text(json.dumps(req,indent=2,ensure_ascii=False),
                                                       encoding='utf-8')
