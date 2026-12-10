# -*- coding: utf-8 -*-
"""Second pass: quantify the '-' placeholder encoding, label leakage, and time consistency."""
import json

import numpy as np
import pandas as pd

CSV = r"G:/IFFS/datasets/X-IIoTID dataset.csv"
df = pd.read_csv(CSV, dtype=str, low_memory=False)

out = {}
out["shape"] = list(df.shape)

# ---- count literal '-' / empty tokens per column -------------------------
dash = {}
for c in df.columns:
    s = df[c]
    dash[c] = {
        "n_dash": int((s == "-").sum()),
        "n_empty": int((s == "").sum()),
        "n_na": int(s.isna().sum()),
    }
out["placeholder_counts"] = dash

cols_with_dash = {c: v["n_dash"] for c, v in dash.items() if v["n_dash"] > 0}
out["columns_containing_dash"] = dict(
    sorted(cols_with_dash.items(), key=lambda kv: -kv[1])
)

# ---- can every non-dash value be parsed as float? -----------------------
numeric_like = [
    "Duration", "Scr_bytes", "Des_bytes", "missed_bytes", "Scr_pkts", "Scr_ip_bytes",
    "Des_pkts", "Des_ip_bytes", "total_bytes", "total_packet", "paket_rate", "byte_rate",
    "Scr_packts_ratio", "Des_pkts_ratio", "Scr_bytes_ratio", "Des_bytes_ratio",
    "Avg_user_time", "Std_user_time", "Avg_nice_time", "Std_nice_time",
    "Avg_system_time", "Std_system_time", "Avg_iowait_time", "Std_iowait_time",
    "Avg_ideal_time", "Std_ideal_time", "Avg_tps", "Std_tps", "Avg_rtps", "Std_rtps",
    "Avg_wtps", "Std_wtps", "Avg_ldavg_1", "Std_ldavg_1", "Avg_kbmemused",
    "Std_kbmemused", "Avg_num_Proc/s", "Std_num_proc/s", "Avg_num_cswch/s",
    "std_num_cswch/s", "Timestamp",
]
bad = {}
for c in numeric_like:
    if c not in df.columns:
        continue
    s = df[c].replace("-", np.nan)
    conv = pd.to_numeric(s, errors="coerce")
    n_bad = int(conv.isna().sum() - s.isna().sum())
    if n_bad:
        bad[c] = n_bad
out["unparsable_numeric_cells"] = bad

# ---- constant / zero-variance columns -----------------------------------
const = [c for c in df.columns if df[c].nunique(dropna=False) <= 1]
out["constant_columns"] = const

# ---- label leakage candidates -------------------------------------------
leak = []
for c in df.columns:
    if c.startswith("class"):
        continue
    ct = pd.crosstab(df[c], df["class3"])
    if ct.shape[0] > 1 and ct.shape[0] < 60:
        # how concentrated is each value in one class?
        purity = (ct.max(axis=1) / ct.sum(axis=1)).mean()
        if purity > 0.9:
            leak.append((c, round(float(purity), 4), int(ct.shape[0])))
out["near_deterministic_features"] = sorted(leak, key=lambda t: -t[1])

# ---- OSSEC alert level distribution by class ----------------------------
if {"OSSEC_alert_level", "class1"}.issubset(df.columns):
    ct = pd.crosstab(df["class1"], df["OSSEC_alert_level"])
    out["ossec_level_by_class1"] = json.loads(ct.to_json(orient="index"))

# ---- host-resource block: identical values within 10 s windows ----------
host_cols = [c for c in df.columns if c.startswith(("Avg_", "Std_", "std_"))]
out["host_resource_columns"] = host_cols
out["n_host_resource_columns"] = len(host_cols)

# ---- time consistency: Date vs Timestamp --------------------------------
d = pd.to_datetime(df["Date"], format="%d/%m/%Y", errors="coerce")
t = pd.to_numeric(df["Timestamp"].replace("-", np.nan), errors="coerce")
tday = pd.to_datetime(t, unit="s").dt.normalize()
mismatch = (d.notna() & tday.notna() & (d != tday))
out["time"] = {
    "n_date_unparsed": int(d.isna().sum()),
    "n_ts_missing": int(t.isna().sum()),
    "n_date_ts_day_mismatch": int(mismatch.sum()),
    "date_min": str(d.min().date()),
    "date_max": str(d.max().date()),
    "ts_min_iso": str(pd.to_datetime(t.min(), unit="s")),
    "ts_max_iso": str(pd.to_datetime(t.max(), unit="s")),
}
if mismatch.any():
    sub = df.loc[mismatch, ["Date", "Timestamp", "class1"]].head(5)
    out["time"]["mismatch_examples"] = sub.to_dict("records")

# ---- Protocol / Service / Conn_state ------------------------------------
for c in ["Protocol", "Service", "Conn_state", "anomaly_alert", "OSSEC_alert"]:
    out[f"vc_{c}"] = {str(k): int(v) for k, v in df[c].value_counts(dropna=False).items()}

# ---- class1 x Service ---------------------------------------------------
if "Service" in df.columns:
    ct = pd.crosstab(df["class1"], df["Service"])
    out["class1_x_service"] = json.loads(ct.to_json(orient="index"))

# ---- duplicates ---------------------------------------------------------
out["n_duplicate_rows"] = int(df.duplicated().sum())
feat_only = [c for c in df.columns if not c.startswith("class")]
out["n_duplicate_rows_ignoring_labels"] = int(df[feat_only].duplicated().sum())

with open(r"G:/IFFS/utils/xiiotid_profile2.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)

print("dash columns:", len(out["columns_containing_dash"]))
for k, v in list(out["columns_containing_dash"].items())[:15]:
    print(f"  {k:32s} {v:>8d}  ({v/len(df)*100:.2f}%)")
print("constant:", const)
print("time:", out["time"])
print("dups:", out["n_duplicate_rows"], "feat-only:", out["n_duplicate_rows_ignoring_labels"])
print("unparsable:", bad)
print("near-deterministic:", out["near_deterministic_features"][:8])
