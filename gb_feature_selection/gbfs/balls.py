"""Deterministic 2-means trees with a supervised stopping rule.

The stopping rule decides granularity, so it is the only place where labels
enter ball generation. Four modes are provided:

``gini``
    Split for a local, sample-weighted Gini decrease above min_gini_drop.

``bic``
    Compare sample-weighted class entropy reduction with a complexity
    penalty. Uses both children and ignores purity_limit.

``absolute``
    Stop when a node's purity reaches ``purity_limit``. This is the textbook
    granular-ball rule and reproduces the earlier runs. On a C-class problem
    the tolerated impurity is ``1 - purity_limit`` regardless of C, so a
    threshold calibrated on binary data (0.93) fires only in the few pockets
    that happen to be almost single-class; measured on the 4-class demo
    bundle it changes a handful of nodes and leaves the greedy selection
    untouched.

``gain`` (default)
    Stop when the best available split raises purity by less than
    ``1 - purity_limit``. The quantity is a difference of two purities in
    [0, 1], so it does not depend on the number of classes, and it always has
    an operating range: mixed nodes keep splitting, already-concentrated
    nodes merge. ``purity_limit`` keeps its meaning as *how concentrated a
    node must be before refinement stops paying*.
"""
from __future__ import annotations
import numpy as np
from sklearn.cluster import KMeans


def purity(counts):
    return float(counts.max() / counts.sum())


def bic_improvement(y, side):
    """Net bits saved by two multinomial leaves versus one (BIC heuristic)."""
    def cost(counts):
        positive = counts[counts > 0]
        return positive @ np.log2(positive.sum() / positive)

    parent = np.bincount(y)
    right = np.bincount(y[side], minlength=len(parent))
    extra = np.count_nonzero(parent) - 1
    return (cost(parent) - cost(right) - cost(parent - right)
            - .5 * extra * np.log2(len(y)))


def gini_drop(y, side):
    """Equivalent to parent Gini minus the size-weighted child impurities."""
    total = np.bincount(y)
    right = np.bincount(y[side], minlength=len(total))
    left = total - right
    fraction = right.sum() / len(y)
    diff = left / left.sum() - right / right.sum()
    return fraction * (1 - fraction) * (diff @ diff)


class BallTree:
    MODES = ("absolute", "gain", "bic", "gini")

    def __init__(self, min_leaf=24, purity_limit=.95, max_depth=12, max_iter=20,
                 purity_mode="gain", min_gini_drop=.01):
        if not 0 <= min_gini_drop <= 1:
            raise ValueError("min_gini_drop must be in [0,1]")
        self.min_gini_drop = min_gini_drop
        if min_leaf < 1 or not 0 < purity_limit <= 1 or max_depth < 0:
            raise ValueError("invalid tree constraints")
        if purity_mode not in self.MODES:
            raise ValueError(f"purity_mode must be one of {self.MODES}")
        self.min_leaf, self.purity_limit = min_leaf, purity_limit
        self.max_depth, self.max_iter = max_depth, max_iter
        self.purity_mode = purity_mode

    @staticmethod
    def partition(x, a, b):
        # Equivalent to comparing squared distances; avoids N x N distance arrays.
        return (2.0 * (x @ (b - a)) > (b @ b - a @ a)).astype(np.int8)

    def _centres(self, subset):
        """Two farthest-point initialisation followed by Lloyd iterations."""
        mid = subset.mean(axis=0)
        a = subset[np.argmax(np.sum((subset-mid)**2, axis=1))]
        b = subset[np.argmax(np.sum((subset-a)**2, axis=1))]
        for _ in range(self.max_iter):
            side = self.partition(subset, a, b).astype(bool)
            if not side.any() or side.all():
                break
            na, nb = subset[~side].mean(axis=0), subset[side].mean(axis=0)
            if np.allclose(a, na) and np.allclose(b, nb):
                return na, nb
            a, b = na, nb
        return a, b

    def fit(self, X, y=None):
        self.nodes, self.n_leaves = [], 0
        # Every leaf is charged to exactly one reason, so the accounting below
        # sums to n_leaves. A silent zero on the supervised counter is the
        # failure this module is written to expose.
        self.stops = dict(no_features=0, size=0, depth=0, purity=0, gain=0, bic=0, gini=0, no_split=0)

        def leaf(pos):
            self.nodes[pos] = int(self.n_leaves)
            self.n_leaves += 1
            return pos

        def grow(idx, depth):
            pos = len(self.nodes); self.nodes.append(None)
            subset = X[idx]
            if not X.shape[1]:
                self.stops["no_features"] += 1; return leaf(pos)
            if len(idx) < 2 * self.min_leaf:
                self.stops["size"] += 1; return leaf(pos)
            if depth >= self.max_depth:
                self.stops["depth"] += 1; return leaf(pos)
            p0 = purity(np.bincount(y[idx])) if y is not None else None
            if y is not None and self.purity_mode == "absolute" and p0 >= self.purity_limit:
                self.stops["purity"] += 1; return leaf(pos)

            a, b = self._centres(subset)
            side = self.partition(subset, a, b).astype(bool)
            if min(int(side.sum()), int((~side).sum())) < self.min_leaf:
                self.stops["no_split"] += 1; return leaf(pos)
            if y is not None and self.purity_mode == "gini":
                if gini_drop(y[idx], side) <= self.min_gini_drop:
                    self.stops["gini"] += 1; return leaf(pos)
            if y is not None and self.purity_mode == "bic":
                if bic_improvement(y[idx], side) <= 0:
                    self.stops["bic"] += 1; return leaf(pos)
            if y is not None and self.purity_mode == "gain":
                pL = purity(np.bincount(y[idx[~side]]))
                pR = purity(np.bincount(y[idx[side]]))
                # max() >= p0 always holds: splitting cannot raise the error rate.
                if max(pL, pR) - p0 < 1.0 - self.purity_limit:
                    self.stops["gain"] += 1; return leaf(pos)

            left, right = grow(idx[~side], depth + 1), grow(idx[side], depth + 1)
            self.nodes[pos] = (a.copy(), b.copy(), left, right); return pos

        grow(np.arange(len(X)), 0)
        return self

    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        stack = [(0, np.arange(len(X)))]
        while stack:
            pos, idx = stack.pop()
            if not len(idx): continue
            node = self.nodes[pos]
            if isinstance(node, int):
                result[idx] = node; continue
            a,b,left,right = node
            bits = self.partition(X[idx], a, b).astype(bool)
            stack.extend([(left,idx[~bits]),(right,idx[bits])])
        return result

    @property
    def supervised_stops(self):
        return sum(self.stops.get(k,0) for k in ("purity","gain","bic","gini"))


class Grouping:
    """Common training and held-out routing. Equal-M uses M on its own current S."""
    def __init__(self, kind, options, seed):
        self.kind, self.options, self.seed = kind, options, seed

    def fit(self, X, y):
        self.tree = BallTree(**self.options).fit(X, None if self.kind == 'geometry' else y)
        self.cluster = None
        if self.kind == 'equal_m' and self.tree.n_leaves > 1 and X.shape[1]:
            self.cluster = KMeans(n_clusters=self.tree.n_leaves, n_init=3,
                                  random_state=self.seed).fit(X)
        labels = self._route(X)
        # Dense IDs are needed even if equivalent centers leave empty clusters.
        self.occupied = np.unique(labels)
        return self

    def _route(self, X):
        return self.tree.predict(X) if self.cluster is None else self.cluster.predict(X)

    def predict(self, X):
        labels = self._route(X)
        if not np.isin(labels, self.occupied).all():
            raise RuntimeError("unoccupied training group encountered")
        return np.searchsorted(self.occupied, labels)
