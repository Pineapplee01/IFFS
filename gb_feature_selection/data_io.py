"""CSV interface for numeric, already grouped data. No automatic field discovery."""
import csv
import numpy as np
import pandas as pd


def load_csv(path, features, label="label", fold="fold"):
    names = list(features) + [label, fold]
    if not features or len(names) != len(set(names)) or not all(names):
        raise ValueError("Fields, label and fold must be distinct and nonempty")
    with open(path, encoding="utf-8-sig", newline="") as handle:
        header = next(csv.reader(handle), [])
    if len(header) != len(set(header)) or not set(names).issubset(header):
        raise ValueError("Missing or duplicate CSV columns")
    df = pd.read_csv(path, usecols=names, dtype={label: str}, encoding="utf-8-sig")
    if df[[label, fold]].isna().any().any() or not df[fold].isin([0, 1, 2]).all():
        raise ValueError("Provide nonempty labels and integer folds 0, 1, 2")
    x = df[features].to_numpy(dtype=float)
    if np.isinf(x).any() or (x < 0).any():
        raise ValueError("Expected nonnegative numeric fields or missing values")
    return x, df[label].to_numpy(), df[fold].to_numpy(dtype=int)
