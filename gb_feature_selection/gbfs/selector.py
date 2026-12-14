"""Greedy local feature selection; no neural gate, no validation labels used to fit."""
from __future__ import annotations
import numpy as np
from .balls import Grouping
from .information import scores, global_bins, conditional_entropy


class LocalSelector:
    def __init__(self, k, grouping="purity", redundancy=True, seed=42,
                 candidate_encoding="binary", **tree_options):
        if candidate_encoding not in ("binary", "quantile"):
            raise ValueError("candidate_encoding must be binary or quantile")
        self.candidate_encoding = candidate_encoding
        self.k, self.grouping, self.redundancy = k, grouping, redundancy
        self.seed, self.tree_options = seed, tree_options

    def fit(self, X, y, names):
        if not 1 <= self.k <= X.shape[1]: raise ValueError("k out of range")
        self.selected_, self.history_, self.rules_, self.candidates_ = [], [], [], []
        self.names = list(names)
        enc, self.thresholds_ = global_bins(X, return_cuts=True)
        codes = enc if self.candidate_encoding == "quantile" else None
        for step in range(self.k):
            columns = list(self.selected_)
            balls = Grouping(self.grouping, self.tree_options, self.seed).fit(X[:, columns], y)
            g = balls.predict(X[:, columns])
            vals, cut, entropy = scores(X, y, g, columns, self.redundancy, codes)
            # The first anchor is a *global* empirical MI using the same 10-bin
            # rule as the Global-MI baseline. Later steps use local conditional gains.
            if not columns:
                C = int(y.max()) + 1
                vals = [(i, base_entropy, base_entropy) for i in range(X.shape[1])
                        for base_entropy in [max(0., entropy - conditional_entropy(y, enc[:,i], C))]]
            self.candidates_.extend(dict(step=step+1,field=self.names[i],raw_gain=b,score=s)
                                    for i,b,s in vals)
            # Tolerance makes numerical ties independent of last-bit entropy roundoff.
            vmax = max(v[2] for v in vals)
            j, raw, score = next(v for v in vals if v[2] >= vmax-1e-12)
            self.rules_.append((columns, balls, cut[:,j], j))
            self.selected_.append(j)
            nc = int(y.max()) + 1
            cnt = np.bincount(nc*g+y, minlength=nc*(int(g.max())+1)).reshape(-1,nc)
            mixed = ((cnt > 0).sum(axis=1) > 1)[g]
            self.history_.append(dict(step=step+1, field=self.names[j], groups=len(np.unique(g)),
                                      mixed_fraction=float(mixed.mean()), residual_entropy=entropy,
                                      raw_gain=raw, score=score,
                                      n_leaves=balls.tree.n_leaves,
                                      stop_rule=balls.tree.purity_mode,
                                      supervised_stops=balls.tree.supervised_stops,
                                      size_stops=balls.tree.stops['size'],
                                      depth_stops=balls.tree.stops['depth'],
                                      nosplit_stops=balls.tree.stops['no_split']))
        return self

    def local_counts(self, X, y, class_names, split):
        """Apply the training tree and cutoffs verbatim, including on validation."""
        rows = []
        for step,(cols,grouping,cut,j) in enumerate(self.rules_,1):
            g = grouping.predict(X[:, cols])
            if self.candidate_encoding == "quantile":
                edges = self.thresholds_[j]
                b = np.searchsorted(edges, X[:,j], side="left")
                # Each threshold is the inclusive upper bound of its bin.
                upper = np.broadcast_to(np.r_[edges, np.inf], (len(cut), len(edges)+1))
            else:
                b = (X[:,j] > cut[g]).astype(int)
                upper = np.column_stack([cut,cut])
            bins = np.zeros((*upper.shape,len(class_names)), dtype=int); np.add.at(bins,(g,b,y),1)
            for m in range(len(cut)):
                for side in range(upper.shape[1]):
                    for cid, name in enumerate(class_names):
                        rows.append(dict(step=step,field=self.names[j], split=split,ball=m,
                                         threshold=float(upper[m,side]),side=side,label=str(name),
                                         count=int(bins[m,side,cid])))
        return rows
