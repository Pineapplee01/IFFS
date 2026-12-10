# -*- coding: utf-8 -*-
"""Comprehensive profiling of the X-IIoTID CSV as shipped on disk."""
import json
import os
import sys

import numpy as np
import pandas as pd

CSV = r"G:/IFFS/datasets/X-IIoTID dataset.csv"
OUT = r"G:/IFFS/utils/xiiotid_profile.json"

report = {}

# ---------------------------------------------------------------- load
df = pd.read_csv(CSV, low_memory=False)
report["shape"] = list(df.shape)
report["columns"] = list(df.columns)
report["n_columns"] = len(df.columns)

# ---------------------------------------------------------------- dtypes
dtype_tab = []
for c in df.columns:
    s = df[c]
    dtype_tab.append(
        {
            "column": c,
            "pandas_dtype": str(s.dtype),
            "n_unique": int(s.nunique(dropna=True)),
            "n_missing": int(s.isna().sum()),
            "pct_missing": round(float(s.isna().mean() * 100), 4),
            "example": (None if s.dropna().empty else str(s.dropna().iloc[0])[:60]),
        }
    )
report["column_profile"] = dtype_tab

# ---------------------------------------------------------------- labels
for lab in ["class1", "class2", "class3"]:
    if lab in df.columns:
        vc = df[lab].value_counts(dropna=False)
        report[f"{lab}_counts"] = {str(k): int(v) for k, v in vc.items()}
        report[f"{lab}_n_unique"] = int(df[lab].nunique())

# cross tab class1 -> class2, class2 -> class3
if {"class1", "class2"}.issubset(df.columns):
    ct = pd.crosstab(df["class1"], df["class2"])
    report["crosstab_class1_class2"] = json.loads(ct.to_json(orient="index"))
if {"class2", "class3"}.issubset(df.columns):
    ct = pd.crosstab(df["class2"], df["class3"])
    report["crosstab_class2_class3"] = json.loads(ct.to_json(orient="index"))

# ---------------------------------------------------------------- time
if "Timestamp" in df.columns:
    ts = pd.to_numeric(df["Timestamp"], errors="coerce")
    report["timestamp"] = {
        "min": int(ts.min()),
        "max": int(ts.max()),
        "min_iso": str(pd.to_datetime(ts.min(), unit="s")),
        "max_iso": str(pd.to_datetime(ts.max(), unit="s")),
        "span_days": round((ts.max() - ts.min()) / 86400.0, 2),
        "n_nan": int(ts.isna().sum()),
    }
if "Date" in df.columns:
    d = pd.to_datetime(df["Date"], format="%d/%m/%Y", errors="coerce")
    report["date"] = {
        "parsed_ok": int(d.notna().sum()),
        "min": str(d.min().date()) if d.notna().any() else None,
        "max": str(d.max().date()) if d.notna().any() else None,
        "n_distinct_days": int(d.dt.date.nunique()),
    }
    report["rows_per_day"] = {
        str(k): int(v) for k, v in d.dt.date.value_counts().sort_index().items()
    }

# ---------------------------------------------------------------- categorical
for c in ["Protocol", "Service", "Conn_state", "OSSEC_alert", "anomaly_alert"]:
    if c in df.columns:
        vc = df[c].value_counts(dropna=False).head(30)
        report[f"valuecounts_{c}"] = {str(k): int(v) for k, v in vc.items()}

# ---------------------------------------------------------------- network endpoints
for c in ["Scr_IP", "Des_IP"]:
    if c in df.columns:
        vc = df[c].value_counts(dropna=False).head(25)
        report[f"top_{c}"] = {str(k): int(v) for k, v in vc.items()}
        report[f"n_unique_{c}"] = int(df[c].nunique())

if {"Scr_IP", "Des_IP", "class1"}.issubset(df.columns):
    atk = df[df["class1"] != "Normal"]
    report["attack_src_IP"] = {
        str(k): int(v) for k, v in atk["Scr_IP"].value_counts().head(15).items()
    }

# ---------------------------------------------------------------- missing / dup
report["n_full_duplicate_rows"] = int(df.duplicated().sum())
report["n_dup_on_label_and_flow"] = None

# ---------------------------------------------------------------- numeric summary
num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
report["n_numeric_cols"] = len(num_cols)
summary = df[num_cols].describe().T
report["numeric_summary"] = json.loads(summary.to_json(orient="index"))

# constant columns
report["constant_columns"] = [
    c for c in num_cols if df[c].nunique(dropna=True) <= 1
]

# ---------------------------------------------------------------- per-class protocol/service
if "class1" in df.columns:
    for c in ["Protocol", "Service"]:
        if c in df.columns:
            ct = pd.crosstab(df[c], df["class1"])
            report[f"crosstab_{c}_class1"] = json.loads(ct.to_json(orient="index"))

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=1)

print("rows", report["shape"][0], "cols", report["shape"][1])
print("class1:", report.get("class1_counts"))
print("class3:", report.get("class3_counts"))
print("date:", report.get("date"))
print("ts:", report.get("timestamp"))
print("written", OUT)
