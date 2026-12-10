# -*- coding: utf-8 -*-
"""Fourth pass: numeric distributions per class, duplicate concentration, protocol-per-attack."""
import numpy as np
import pandas as pd

CSV = r"G:/IFFS/datasets/X-IIoTID dataset.csv"
cols = ["Duration", "Scr_bytes", "Des_bytes", "Scr_pkts", "Des_pkts", "total_bytes",
        "total_packet", "paket_rate", "byte_rate", "Avg_user_time", "Avg_ideal_time",
        "Avg_kbmemused", "Avg_num_cswch/s", "class1", "class2", "Service", "Protocol",
        "OSSEC_alert_level", "anomaly_alert"]
df = pd.read_csv(CSV, usecols=cols, dtype=str, low_memory=False)

num = ["Duration", "Scr_bytes", "Des_bytes", "Scr_pkts", "Des_pkts", "total_bytes",
       "total_packet", "paket_rate", "byte_rate", "Avg_user_time", "Avg_ideal_time",
       "Avg_kbmemused", "Avg_num_cswch/s"]
for c in num:
    df[c] = pd.to_numeric(df[c].replace("-", np.nan), errors="coerce")

print("=== overall numeric summary (NaN from '-' excluded) ===")
print(df[num].describe(percentiles=[0.5, 0.95, 0.99]).T[["count", "mean", "std", "min", "50%", "99%", "max"]].to_string(float_format=lambda x: f"{x:,.4g}"))
print()

print("=== median flow size per attack class ===")
g = df.groupby("class1")[["Duration", "total_bytes", "total_packet", "paket_rate"]].median()
g["n"] = df.groupby("class1").size()
print(g.sort_values("n", ascending=False).to_string(float_format=lambda x: f"{x:,.4g}"))
print()

print("=== duplicate rows by class1 (exact duplicates on the 19 analysed columns) ===")
dupmask = df.duplicated(keep=False)
print(df.loc[dupmask, "class1"].value_counts().head(12).to_string())
print("total rows in duplicate groups:", int(dupmask.sum()))
print()

print("=== protocol per attack class ===")
print(pd.crosstab(df["class1"], df["Protocol"]).to_string())
print()

print("=== anomaly_alert TRUE rate per class2 ===")
df["an"] = df["anomaly_alert"].map({"TRUE": 1, "FALSE": 0})
print((df.groupby("class2")["an"].mean() * 100).round(2).to_string())
