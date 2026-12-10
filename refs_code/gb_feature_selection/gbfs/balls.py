"""Deterministic 2-means trees with an optional *label-based stopping rule*."""
from __future__ import annotations
import numpy as np
from sklearn.cluster import KMeans


def purity(counts):
    return float(counts.max() / counts.sum())


class BallTree:
    def __init__(self, min_leaf=24, purity_limit=.95, max_depth=12, max_iter=20):
        if min_leaf < 1 or not 0 < purity_limit <= 1 or max_depth < 0:
            raise ValueError("invalid tree constraints")
        self.min_leaf, self.purity_limit = min_leaf, purity_limit
        self.max_depth, self.max_iter = max_depth, max_iter

    @staticmethod
    def partition(x, a, b):
        # Equivalent to comparing squared distances; avoids N x N distance arrays.
        return (2.0 * (x @ (b - a)) > (b @ b - a @ a)).astype(np.int8)

    def fit(self, X, y=None):
        self.nodes, self.n_leaves = [], 0
        def grow(idx, depth):
            pos = len(self.nodes); self.nodes.append(None)
            subset = X[idx]
            stop = (not X.shape[1] or len(idx) < 2 * self.min_leaf or depth >= self.max_depth or
                    (y is not None and purity(np.bincount(y[idx])) >= self.purity_limit))
            if not stop:
                mid = subset.mean(axis=0)
                a = subset[np.argmax(np.sum((subset-mid)**2, axis=1))]
                b = subset[np.argmax(np.sum((subset-a)**2, axis=1))]
                for _ in range(self.max_iter):
                    side = self.partition(subset, a, b).astype(bool)
                    if not side.any() or side.all():
                        break
                    na, nb = subset[~side].mean(axis=0), subset[side].mean(axis=0)
                    if np.allclose(a, na) and np.allclose(b, nb):
                        a, b = na, nb; break
                    a, b = na, nb
                side = self.partition(subset, a, b).astype(bool)
                if min(side.sum(), (~side).sum()) >= self.min_leaf:
                    left, right = grow(idx[~side], depth + 1), grow(idx[side], depth + 1)
                    self.nodes[pos] = (a.copy(), b.copy(), left, right); return pos
            self.nodes[pos] = int(self.n_leaves); self.n_leaves += 1
            return pos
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
