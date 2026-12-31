"""Portable implementation of the historical jointstudy own-path selection."""
import numpy as np

from baselines.filters import (cmim, field_scores, paired, information_orders,
                                local_order, omega_order, positive_order)
from .balls import balls, group
from .information import discretize, local_gains, mi
from .validation import Review

LOCAL = ("GB_local", "KM_local", "Blind_local")
FILTERS = ("MI", "mRMR", "JMI", "V1", "GBRS-POS", "GBNRS-Omega", "CMIM")
SPLIT = ("MI6_split", "mRMR6_split", "JMI6_split", "CMIM6_split")
EXTRA = ("GB_full", "SplitMean", "GB_split_greedy")
METHODS = LOCAL + SPLIT + FILTERS + EXTRA


def shortlist(prefix, base, gain, width=6):
    remaining = [j for j in range(len(base)) if j not in prefix]
    rank = sorted(remaining, key=lambda j: (-round(float(gain[j]), 12), -base[j], j))
    best = max(remaining, key=lambda j: base[j])
    return rank, [best] + [j for j in rank if j != best][:width-1]


def screen(view, prefix, method, counts=None):
    x, y, z, base = view
    if method in LOCAL:
        u = x[:, prefix]
        regions = balls(u, y)
        if method != "GB_local":
            n = regions.max() + 1
            regions, _ = group(method.split("_")[0], u, y, regions, 42)
            if len(np.unique(regions)) != n:
                raise ValueError("Matched partition lost one or more regions")
        if counts is not None:
            counts.append(int(regions.max()) + 1)
        return local_gains(regions, z, y)
    kind = method.split("6_")[0]
    if kind == "MI":
        return base
    values = np.stack([field_scores(z, y, j, kind) for j in prefix])
    return paired(prefix, base, values, kind)


def select(raw, labels, groups, k=5, methods=("GB_local",), seed=17101):
    """Return zero-based selection orders and review traces. Supply training rows only."""
    raw = np.asarray(raw, dtype=float)
    groups, labels = np.asarray(groups), np.asarray(labels)
    if raw.ndim != 2 or labels.shape != (len(raw),) or groups.shape != labels.shape:
        raise ValueError("Expected a feature matrix and two aligned vectors")
    if np.isinf(raw).any() or (raw < 0).any():
        raise ValueError("Expected nonnegative measurements or NaN")
    if not isinstance(k, (int, np.integer)) or not 1 <= k <= raw.shape[1]:
        raise ValueError("Budget must be between 1 and the number of candidate fields")
    if not methods or len(set(methods)) != len(methods) or set(methods) - set(METHODS):
        raise ValueError(f"Choose distinct methods from {METHODS}")
    classes, y = np.unique(labels, return_inverse=True)
    folds = np.unique(groups)
    if len(classes) < 2 or len(folds) != 2 or any(
        len(np.unique(y[groups == f])) != len(classes) for f in folds
    ):
        raise ValueError("Need two training folds, each with all classes")
    review = Review(raw, y, groups, seed)
    views = []
    for x, target, _, _ in review.inner:
        z = discretize(x)
        views.append((x, target, z, np.array([mi(col, target) for col in z.T])))
    orders, traces = {}, {}
    if set(methods).intersection(("MI", "mRMR", "JMI")):
        filters, _ = information_orders(review.z, y, k)
    for method in methods:
        if method in FILTERS:
            if method == "V1":
                order, _ = local_order(review.x, review.z, y, k, review.base)
            elif method == "CMIM":
                order = cmim(review.z, y, review.base, k)
            elif method == "GBNRS-Omega":
                order = omega_order(review.x, y, review.base)[:k]
            elif method == "GBRS-POS":
                order, _ = positive_order(review.x, y, k, review.base)
            else:
                order = filters[method]
            orders[method] = order
            continue
        prefix = (review.first,)
        traces[method] = []
        while len(prefix) < k:
            used = [(review.x, review.y, review.z, review.base)] if method == "GB_full" else views
            rule = "GB_local" if method in EXTRA else method
            counts = []
            gain = np.mean([screen(view, prefix, rule, counts) for view in used], axis=0)
            rank, short = shortlist(prefix, review.base, gain, 4 if method == "SplitMean" else 6)
            if method == "GB_split_greedy":
                traces[method].append(dict(pre=list(prefix), short=[], pick=rank[0], counts=counts,
                                           gain=gain.tolist(), scores=[]))
                prefix += (rank[0],)
                continue
            scores = [review.validate(prefix + (j,)) for j in short]
            pick = max(range(len(short)), key=lambda i: (
                round(float(np.mean(scores[i])), 12), -rank.index(short[i])
            ))
            traces[method].append(dict(pre=list(prefix), short=short, pick=short[pick], counts=counts,
                                       gain=gain.tolist(), scores=scores))
            prefix += (short[pick],)
        orders[method] = list(prefix)
    return orders, traces
