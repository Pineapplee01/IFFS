"""Portable multiclass flow-data preparation; independent of either learner."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


ROLES = ("train", "val", "test")
DATA_VERSION = 1
MISSING = {"", "-", "?", "na", "nan", "null", "none", "inf", "+inf", "-inf"}
# Negative checks guard obvious targets and identifiers. Explicit field allowlist is still required.
DENY = {"ip", "srcip", "dstip", "scrip", "desip", "sourceip", "destinationip",
        "srcaddr", "dstaddr", "srcaddress", "dstaddress", "flowid", "flowkey",
        "date", "time", "timestamp", "starttime", "endtime", "lasttime",
        "srcport", "dstport", "scrport", "desport", "sourceport", "destinationport",
        "sport", "dport", "deviceid", "sessionid", "rowid", "sipid", "dipid",
        "attack", "target", "attacks", "normalattack", "category", "class",
        "ossec", "uri", "dnsquery", "certificatesubject", "id", "split"}


def _key(name):
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _hash_strings(vals):
    h = hashlib.sha256()
    for s in vals:
        raw = str(s).encode("utf-8")
        h.update(len(raw).to_bytes(8, "big"))
        h.update(raw)
    return h.hexdigest()


def _json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


@dataclass
class Bundle:
    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    train_ids: np.ndarray
    val_ids: np.ndarray
    test_ids: np.ndarray
    feature_names: list
    class_names: list
    fingerprint: str
    manifest: dict
    normal_id: int = 0


def load_bundle(data_dir, verify=True):
    root = Path(data_dir)
    m = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if m["format_version"] != DATA_VERSION:
        raise ValueError("Unknown dataset bundle version.")
    if verify and file_hash(root / "bundle.npz") != m["bundle_sha256"]:
        raise ValueError("Dataset fingerprint mismatch. Recreate or restore the original bundle.")
    with np.load(root / "bundle.npz", allow_pickle=False) as z:
        parts = {k: z[k] for k in z.files}
    return Bundle(**parts, feature_names=m["feature_names"], class_names=m["class_names"],
                  fingerprint=m["bundle_sha256"], manifest=m)


def transform_unlabeled_csv(data_dir, csv_path, id_column=None):
    """Apply training-fitted options in manifest.json to new, unlabeled CSV rows.

    Only explicit feature and optional ID columns are read. There is no fit, role
    assignment or category discovery at inference time. Unknown category / missing
    category => all-zero, missing numeric => training median.
    """
    m = json.loads((Path(data_dir) / "manifest.json").read_text(encoding="utf-8"))
    if m["format_version"] != DATA_VERSION:
        raise ValueError("Unknown preprocessing format version.")
    spec = m["train_preprocessing"]
    required = set(spec)
    if id_column:
        required.add(id_column)
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False, encoding="utf-8-sig",
                     usecols=lambda col: str(col).strip() in required)
    df.columns = df.columns.str.strip()
    absent = required - set(df.columns)
    if absent or df.columns.duplicated().any():
        raise ValueError(f"Missing or duplicated input columns: {sorted(absent)}")
    if df.empty:
        raise ValueError("Inference CSV has no records.")
    ids = (df[id_column].str.strip().to_numpy(dtype=str) if id_column else
           np.array([str(i) for i in range(len(df))]))
    if (ids == "").any() or len(set(ids)) != len(ids):
        raise ValueError("New CSV row identifiers must be nonempty and unique.")
    columns = {}
    for name, cfg in spec.items():
        raw = _norm_cat(df[name])
        if cfg["kind"] == "categorical":
            for level in cfg["training_levels"]:
                columns[name + "==" + level] = raw.eq(level).fillna(False).to_numpy(dtype=np.float32)
        elif cfg["kind"] == "numeric":
            numeric = pd.to_numeric(raw, errors="coerce")
            x = numeric.to_numpy(dtype=np.float64, na_value=np.nan)
            med, scale = cfg["median"], cfg["scale"]
            columns[name] = np.clip((np.where(np.isfinite(x),x,med)-med)/scale,*cfg["clip"]).astype(np.float32)
        else:
            raise ValueError(f"Unknown encoding for {name}")
    return np.stack([columns[name] for name in m["feature_names"]],axis=1), ids


def _read_cols(path):
    s = Path(path).read_text(encoding="utf-8-sig")
    return [line.strip() for line in s.splitlines() if line.strip() and not line.lstrip().startswith("#")]


def _norm_cat(s):
    s = s.astype("string").str.strip()
    return s.mask(s.str.lower().isin(MISSING))


def _make_roles(frame, ids, labels, split_path, mode, seed, time_col=None, group_col=None):
    n = len(ids)
    roles = np.full(n, "", dtype="<U5")
    if split_path:
        path = Path(split_path)
        if path.suffix.lower() == ".npz":
            with np.load(path, allow_pickle=False) as index:
                for role in ROLES:
                    raw = np.asarray(index[role + "_idx"])
                    if raw.ndim != 1 or raw.dtype.kind not in "iu" or (raw < 0).any() or (raw >= n).any():
                        raise ValueError("NPZ indices must be original zero-based integer CSV positions.")
                    if len(np.unique(raw)) != len(raw) or (roles[raw] != "").any():
                        raise ValueError("Duplicate or overlapping rows in supplied splits.")
                    roles[raw] = role
        else:
            split = pd.read_csv(path, dtype=str, keep_default_na=False)
            if not {"row_id", "split"} <= set(split) or split.row_id.duplicated().any():
                raise ValueError("Split CSV must contain unique row_id and split columns.")
            if not set(split["split"]) <= set(ROLES) or not set(split.row_id) <= set(ids):
                raise ValueError("Unknown split role or unknown split row_id.")
            look = split.set_index("row_id")["split"]
            roles = pd.Series(ids).map(look).fillna("").to_numpy(dtype="<U5")
        # Explicit external subset is allowed; unmatched source rows are never used.
    elif mode == "stratified":
        if group_col:
            raise ValueError("Use --split-mode group, time, or supplied group-safe indices.")
        tr, both = train_test_split(np.arange(n), train_size=.60, stratify=labels, random_state=seed)
        va, te = train_test_split(both, train_size=.40, stratify=labels[both], random_state=seed+1)
        roles[tr], roles[va], roles[te] = "train", "val", "test"
    elif mode == "group":
        if not group_col:
            raise ValueError("--split-mode group requires --group-column.")
        groups = _norm_cat(frame[group_col])
        if groups.isna().any():
            raise ValueError("Missing group identifiers.")
        vals = np.asarray(sorted(groups.unique()), dtype=str)
        if len(vals) < 5:
            raise ValueError("Too few distinct groups for this generated split; supply audited split CSV.")
        np.random.default_rng(seed).shuffle(vals)
        a, b = max(1, int(.6*len(vals))), min(len(vals)-1, max(2, int(.76*len(vals))))
        role_map = {g: r for xs,r in ((vals[:a],"train"), (vals[a:b],"val"),(vals[b:],"test")) for g in xs}
        roles = groups.map(role_map).to_numpy(dtype="<U5")
    elif mode == "time":
        if not time_col:
            raise ValueError("--split-mode time requires --time-column (ISO UTC or numeric).")
        s = frame[time_col]
        numeric = pd.to_numeric(s, errors="coerce")
        ts = numeric if numeric.notna().all() else pd.to_datetime(s, utc=True, errors="raise", format="mixed")
        if ts.isna().any():
            raise ValueError("Missing time values.")
        ordered = ts.sort_values(kind="stable").to_numpy()
        a, b = ordered[int(.60*n)], ordered[int(.76*n)]
        if a == b:
            raise ValueError("Coincident time boundaries. Supply explicit session-safe indices.")
        roles[ts < a] = "train"
        roles[(ts >= a) & (ts < b)] = "val"
        roles[ts >= b] = "test"
        if group_col:
            # Purge whole groups spanning either boundary (never move future records backwards).
            grp = _norm_cat(frame[group_col])
            if grp.isna().any():
                raise ValueError("Missing group identifiers.")
            count = pd.DataFrame({"g":grp,"r":roles}).groupby("g")["r"].transform("nunique")
            roles[count.to_numpy() > 1] = ""
    else:
        raise ValueError("Choose --splits or an explicit --split-mode stratified|group|time.")
    if group_col:
        gs = _norm_cat(frame[group_col]); incl = roles != ""
        if gs[incl].isna().any(): raise ValueError("Missing group IDs among selected records.")
        crossings = pd.DataFrame({"g":gs[incl],"r":roles[incl]}).groupby("g")["r"].nunique()
        if (crossings > 1).any():
            raise ValueError("At least one supplied session/group crosses split boundaries; revise indices.")
    if any(not (roles==r).any() for r in ROLES):
        raise ValueError("Each train/val/test partition must be nonempty.")
    return roles


def _fit_transform(frame, features, cats, train_mask):
    cols, names, source, spec, dropped = [], [], {}, {}, []
    for feat in features:
        raw = _norm_cat(frame[feat])
        if feat in cats:
            observed = raw[train_mask].dropna()
            cnt = observed.value_counts()
            if len(cnt) > 24:
                raise ValueError(f"Categorical column {feat!r} has >24 training values; explicitly curate fields.")
            if len(cnt) <= 1 and not (len(cnt)==1 and raw[train_mask].isna().any()):
                dropped.append(feat); continue
            levels = sorted(cnt.index.tolist())
            spec[feat] = {"kind":"categorical","training_levels":levels,"unknown_encoding":"all-zero"}
            for level in levels:
                name = feat + "==" + level
                cols.append(raw.eq(level).fillna(False).to_numpy(dtype=np.float32))
                names.append(name);source[name]=feat
        else:
            numeric = pd.to_numeric(raw, errors="coerce")
            invalid = raw[train_mask].notna() & numeric[train_mask].isna()
            if invalid.any():
                raise ValueError(f"Non-numeric training values in {feat!r}; use --categorical or clean inputs.")
            x = numeric.to_numpy(dtype=np.float64, na_value=np.nan)
            x[~np.isfinite(x)] = np.nan
            obs = x[train_mask & np.isfinite(x)]
            if obs.size == 0 or np.min(obs) == np.max(obs):
                dropped.append(feat); continue
            q1, med, q3 = np.percentile(obs, [25,50,75]); scale=float(q3-q1)
            if scale < 1e-8: scale=1.0
            spec[feat]={"kind":"numeric","median":float(med),"scale":scale,"clip":[-8,8]}
            cols.append(np.clip((np.where(np.isfinite(x),x,med)-med)/scale,-8,8).astype(np.float32))
            names.append(feat);source[feat]=feat
    if not cols or len(names) != len(set(names)):
        raise ValueError("No usable fields or encoded-name collision.")
    return np.stack(cols,axis=1), names, source, spec, dropped


def prepare(csv_path, out, label, normal_label, features, id_col=None, split_path=None,
            mode=None, seed=42, time_col=None, group_col=None, categorical=(),
            synthetic=False, allow_existing=False):
    csv_path, out = Path(csv_path), Path(out)
    out.mkdir(exist_ok=True, parents=True)
    if ((out/"manifest.json").exists() or (out/"bundle.npz").exists()) and not allow_existing:
        raise FileExistsError(f"Prepared data exists at {out}. Choose a new --out or pass --overwrite.")
    requested = set(features) | {c for c in (label, id_col, time_col, group_col) if c}
    frame = pd.read_csv(csv_path, dtype=str, keep_default_na=False, encoding="utf-8-sig",
                        usecols=lambda col: str(col).strip() in requested)
    frame.columns = frame.columns.str.strip()
    if frame.columns.duplicated().any():
        raise ValueError("Non-unique CSV header after stripping spaces.")
    features = list(features); cats=set(categorical)
    if len(features) != len(set(features)) or not features or not cats <= set(features):
        raise ValueError("Use unique nonempty feature names; categorical names must be listed in features-file.")
    required = [*features,label,*[x for x in (id_col,time_col,group_col) if x]]
    if any(k not in frame for k in required):
        raise ValueError(f"Missing columns: {[k for k in required if k not in frame]}. Inspect the source header.")
    forbidden = [f for f in features if f in {label,id_col,time_col,group_col}
        or _key(f) in DENY or re.match(r"^(class\d|label|attacktype|attackcat|attacklabel|anomalyalert|ossec)",_key(f))
        or "alert" in _key(f) or "timestamp" in _key(f)]
    if forbidden: raise ValueError(f"Unusable label, identifier or alert columns: {forbidden}")
    ids = (frame[id_col].str.strip().to_numpy(dtype=str) if id_col else
           np.array([str(i) for i in range(len(frame))]))
    if np.any(ids == "") or len(set(ids.tolist())) != len(ids):
        raise ValueError("Use a stable nonempty unique row ID or omit --id-column for original row numbers.")
    ytxt=frame[label].str.strip()
    if (ytxt=="").any():raise ValueError("Empty reference labels; benchmark simulation requires offline ground truth.")
    labs=ytxt.to_numpy(str)
    roles=_make_roles(frame,ids,labs,split_path,mode,seed,time_col,group_col)
    tr=roles=="train"
    train_classes=set(labs[tr]);normal_label=str(normal_label)
    if normal_label not in train_classes or len(train_classes)<3:
        raise ValueError("Training partition needs the named normal class and at least two attack types.")
    names=[normal_label]+sorted(train_classes-{normal_label})
    if not set(labs[roles!=""])<=train_classes:
        raise ValueError("Validation/test contains classes absent from training. Closed-set protocol requires common label schema.")
    lut={s:i for i,s in enumerate(names)}
    x, fnames, fmap, spec, dropped=_fit_transform(frame,features,cats,tr)
    payload={}; counts={}; role_hash={}; feature_overlap={}
    # Exact equality after train-fit preprocessing is an audit, not proof of duplicated sessions.
    train_rows=set(pd.util.hash_pandas_object(pd.DataFrame(x[tr]),index=False).to_numpy())
    for role in ROLES:
        choose=roles==role
        payload["X_"+role]=x[choose].copy()
        y=payload["y_"+role]=np.asarray([lut[v] for v in labs[choose]],dtype=np.int64)
        payload[role+"_ids"]=ids[choose]
        counts[role]={s:int((y==i).sum()) for i,s in enumerate(names)}
        role_hash[role]=_hash_strings(ids[choose])
        if role!="train":
            row_hash=pd.util.hash_pandas_object(pd.DataFrame(x[choose]),index=False).to_numpy()
            feature_overlap[role]=float(np.mean([h in train_rows for h in row_hash]))
    np.savez_compressed(out/"bundle.npz",**payload)
    pd.DataFrame({"row_id":ids[roles!=""],"split":roles[roles!=""]}).to_csv(out/"splits.csv",index=False)
    manifest={"format_version":DATA_VERSION,"synthetic":synthetic,"source_file":csv_path.name,
       "source_sha256":file_hash(csv_path),"source_rows":len(frame),"excluded_rows":int((roles=="").sum()),
       "split_mode":"external" if split_path else mode,"seed":seed,
       "id_column":id_col,"time_column":time_col,"group_column":group_col,
       "external_splits_sha256":file_hash(split_path) if split_path else None,
       "role_id_hashes":role_hash,"session_overlap_checked":bool(group_col),
       "encoded_vector_match_train_fraction":feature_overlap,"offline_class_counts":counts,
       "class_names":names,"normal_id":0,"feature_names":fnames,"feature_origins":fmap,
       "train_preprocessing":spec,"dropped_train_constant_or_empty":dropped,
       "bundle_sha256":file_hash(out/"bundle.npz")}
    _json(out/"manifest.json",manifest)
    return manifest


def demo(out, rows=2400, seed=42, overwrite=False):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if rows<160:raise ValueError("Use at least 160 synthetic records.")
    if any((out/f).exists() for f in ("manifest.json","synthetic_flows.csv","bundle.npz")) and not overwrite:
        raise FileExistsError("Demo output already exists; choose new path or --overwrite.")
    rng=np.random.default_rng(seed)
    counts=np.array([.44,.25,.19,.12])*rows; counts=counts.astype(int);counts[0]+=rows-counts.sum()
    y=np.repeat(np.arange(4),counts);rng.shuffle(y)
    # Four traffic regimes (numerical simulation, not captured attack signatures).
    duration=np.maximum(.004,rng.lognormal(np.array([-.2,-.38,.55,.16])[y],.60))
    packet=np.maximum(1,np.rint(rng.lognormal(np.array([2.0,2.12,3.25,2.75])[y],.37)))
    byte_rate=rng.lognormal(np.array([4.95,4.97,5.85,5.48])[y],.34)
    short=duration<1.35
    gap=np.maximum(.01,rng.normal(1.1,.35,rows)+(y==1)*short*.82-(y==0)*short*.34)
    burst=np.clip(rng.normal(np.array([.27,.37,.76,.49])[y],.14),0,1)
    upstream=np.clip(rng.normal(np.array([.53,.51,.38,.73])[y],.13), .01,.99)
    d={"duration_s":duration,"packet_count":packet,"avg_packet_bytes":byte_rate,"gap_cv":gap,
       "burst_fraction":burst,"up_fraction":upstream,"up_bytes":packet*byte_rate*upstream,
       "down_bytes":packet*byte_rate*(1-upstream),"packet_rate":packet/duration,
       "payload_fraction":np.clip(rng.normal(.50+(y==3)*.18,.15,rows),0,1),
       "duration_ms_copy":1000*duration,"jitter_related":gap+rng.normal(0,.08,rows)}
    for k in range(6):d[f"unrelated_{k+1}"]=rng.normal(0,1,rows)
    features=list(d)
    df=pd.DataFrame(d);df["record_id"]=[f"DEMO-{i:06d}" for i in range(rows)]
    df["traffic_class"]=np.array(["normal","scan_sim","flood_sim","command_sim"])[y]
    src=out/"synthetic_flows.csv"
    df.to_csv(src,index=False,float_format="%.9g")
    return prepare(src,out,"traffic_class","normal",features,"record_id",mode="stratified",
                   seed=seed,synthetic=True,allow_existing=overwrite)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest="command",required=True)
    d=sub.add_parser("demo",help="Generate reproducible synthetic flows (no download).")
    d.add_argument("--rows",type=int,default=2400);d.add_argument("--seed",type=int,default=42)
    d.add_argument("--out",required=True);d.add_argument("--overwrite",action="store_true")
    p=sub.add_parser("prepare",help="Prepare an explicitly reviewed local CSV.")
    for name in ("csv","features-file","label","normal-label","out"):p.add_argument("--"+name,required=True)
    p.add_argument("--id-column");p.add_argument("--time-column");p.add_argument("--group-column")
    sp=p.add_mutually_exclusive_group(required=True);sp.add_argument("--splits");sp.add_argument("--split-mode",choices=["stratified","time","group"])
    p.add_argument("--seed",type=int,default=42);p.add_argument("--categorical",nargs="*",default=[])
    p.add_argument("--overwrite",action="store_true")
    args=parser.parse_args(argv)
    if args.command=="demo":m=demo(args.out,args.rows,args.seed,args.overwrite)
    else:m=prepare(args.csv,args.out,args.label,args.normal_label,_read_cols(args.features_file),
          args.id_column,args.splits,args.split_mode,args.seed,args.time_column,args.group_column,
          args.categorical,allow_existing=args.overwrite)
    print(json.dumps({"out":args.out,"synthetic":m["synthetic"],"class_names":m["class_names"],
       "shape":[sum(sum(v.values()) for v in m["offline_class_counts"].values()),len(m["feature_names"])],
       "sha256":m["bundle_sha256"]},ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
