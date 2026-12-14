"""Discrete conditional information in bits from training contingencies."""
from __future__ import annotations
import numpy as np


def conditional_entropy(y, group, n_classes):
    """Empirical H(Y|group), summing weighted nonempty cells in bits."""
    y, group = np.asarray(y, dtype=np.int64), np.asarray(group, dtype=np.int64)
    if not len(y) or y.shape != group.shape or y.min() < 0 or group.min() < 0:
        raise ValueError("expected aligned nonempty nonnegative integer arrays")
    counts = np.bincount(group * n_classes + y,
                        minlength=(int(group.max()) + 1) * n_classes).reshape(-1, n_classes)
    row, col = np.nonzero(counts)
    v = counts[row, col].astype(float)
    return float(np.sum(v * np.log2(counts.sum(axis=1)[row] / v)) / len(y))


def gain(y, group, binary_code, n_classes, h_before=None, radix=2):
    """Groupwise, count-weighted reduction; candidate code belongs to parent ball."""
    h_before = conditional_entropy(y, group, n_classes) if h_before is None else h_before
    return max(0.0, h_before - conditional_entropy(y, radix * group + binary_code, n_classes))


def binary_cuts(X, groups, n_groups):
    """Freeze one median per parent ball and numeric feature; carry ties together."""
    t = np.empty((n_groups, X.shape[1]), dtype=float)
    order = np.argsort(groups, kind="stable")
    offsets = np.r_[0, np.cumsum(np.bincount(groups, minlength=n_groups))]
    for i in range(n_groups):
        rows = X[order[offsets[i]:offsets[i+1]]]
        med = np.median(rows, axis=0).astype(float)
        # At a tied maximum the naive <=median cut is empty on the right.
        # Keep ties together and move the threshold to the previous distinct value.
        hi, lo = rows.max(axis=0), rows.min(axis=0)
        for j in np.where((med == hi) & (lo < hi))[0]:
            med[j] = np.max(rows[:,j][rows[:,j] < hi[j]])
        t[i] = med
    return t, (X > t[groups]).astype(np.int64)


def scores(X, y, groups, chosen, use_redundancy=True, candidate_codes=None):
    C = int(y.max()) + 1
    cut, code = binary_cuts(X, groups, int(groups.max()) + 1)
    base_h = conditional_entropy(y, groups, C)
    conditioned = []
    if use_redundancy:
        for j in chosen:
            g = 2 * groups + code[:, j]
            conditioned.append((g, conditional_entropy(y, g, C)))
    candidates, radix = (code, 2) if candidate_codes is None else (candidate_codes, 10)
    out = []
    for j in range(X.shape[1]):
        if j in chosen:
            continue
        base = gain(y, groups, candidates[:, j], C, base_h, radix)
        net = min((gain(y, g, candidates[:, j], C, h, radix) for g, h in conditioned), default=base)
        out.append((j, base, net))
    return out, cut, base_h


def global_bins(X, bins=10, return_cuts=False):
    """Equal-frequency cut points learned exclusively on fit samples."""
    out = np.zeros(X.shape, dtype=np.int64)
    thresholds = []
    for j, x in enumerate(X.T):
        # Binary/discrete low-cardinality inputs must not collapse at a quantile.
        uniq = np.unique(x)
        if len(uniq) <= bins:
            cuts = uniq[:-1]
        else:
            cuts = np.unique(np.quantile(x, np.arange(1, bins) / bins))
            cuts = cuts[(cuts > x.min()) & (cuts < x.max())]
        thresholds.append(cuts)
        out[:, j] = np.searchsorted(cuts, x, side="left")
    return (out, thresholds) if return_cuts else out


def filter_ranking(X, y, k, mode="cmim", bins=10):
    """CMIM: maximize min_s I(Y;c|s); Global MI: maximize I(Y;c)."""
    if mode not in {"cmim", "global_mi"}:
        raise ValueError(mode)
    codes = global_bins(X, bins)
    C = int(y.max()) + 1
    zero = np.zeros(len(y), dtype=np.int64)
    hy = conditional_entropy(y, zero, C)
    score = np.array([hy - conditional_entropy(y, x, C) for x in codes.T])
    ranking = []
    for _ in range(k):
        j = int(np.argmax(score))
        ranking.append(j); score[j] = -np.inf
        if mode == "cmim":
            cond = codes[:, j]; h = conditional_entropy(y, cond, C)
            for c in np.flatnonzero(np.isfinite(score)):
                v = h - conditional_entropy(y, bins * cond + codes[:, c], C)
                score[c] = min(score[c], max(0., v))
    return ranking
