# -*- coding: utf-8 -*-
"""Third pass: timezone offset, per-day coverage, host-feature window sharing, service-class matrix."""
import numpy as np
import pandas as pd

CSV = r"G:/IFFS/datasets/X-IIoTID dataset.csv"
df = pd.read_csv(
    CSV,
    usecols=["Date", "Timestamp", "Protocol", "Service", "class1", "class2",
             "Avg_user_time", "Std_user_time", "Duration", "Scr_IP", "Des_IP"],
    dtype=str,
    low_memory=False,
)

d = pd.to_datetime(df["Date"], format="%d/%m/%Y", errors="coerce")
t = pd.to_numeric(df["Timestamp"].replace("-", np.nan), errors="coerce")
t_utc = pd.to_datetime(t, unit="s")

# offset in hours between the Date label and the UTC timestamp
offset = (d - t_utc.dt.normalize()).dt.total_seconds() / 3600.0
print("=== Date-minus-UTC-midnight offset (hours) ===")
print(offset.value_counts().head(8).to_string())
print()

# localised timestamp
t_loc = t_utc + pd.Timedelta(hours=11)
print("agreement with +11h shift:", float((t_loc.dt.normalize() == d).mean()))
print()

print("=== rows per calendar day (Date column) ===")
per_day = d.dt.date.value_counts().sort_index()
print(per_day.to_string())
print()

print("=== attack coverage per day ===")
atk = df["class2"] != "Normal"
tab = pd.crosstab(d.dt.date, df["class2"])
tab = tab.loc[per_day.index]
print(tab.to_string())
print()

print("=== Service x class2 (row %) ===")
ct = pd.crosstab(df["Service"], df["class2"])
print(ct.to_string())
print()

print("=== host-feature 10 s window sharing ===")
h = df[["Avg_user_time", "Std_user_time"]].replace("-", np.nan)
dupwin = h.duplicated(keep=False).mean()
print("share of rows whose (Avg_user_time,Std_user_time) pair repeats:", round(float(dupwin), 4))
print("n distinct pairs:", int(h.drop_duplicates().shape[0]))
print()

print("=== Duration stats (numeric, after '-' removal) ===")
dur = pd.to_numeric(df["Duration"].replace("-", np.nan), errors="coerce")
print(dur.describe(percentiles=[0.5, 0.9, 0.99]).to_string())
