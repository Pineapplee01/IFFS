"""G1. The only change to BallTree is a fallback when the original split is illegal."""
import numpy as np
from gbfs.balls import BallTree

SSE_TOL = 1e-12
CATEGORIES = ('size', 'depth', 'bic', 'indivisible', 'no_axis', 'no_valid', 'rejected', 'accepted')


def smaller(side):
    n1 = int(side.sum())
    return min(n1, len(side)-n1)


def axis_seeds(x, min_leaf):
    mean = x.mean(axis=0)
    for j in range(x.shape[1]):
        values, counts = np.unique(x[:, j], return_counts=True)
        if len(values) < 2:
            continue
        sizes = np.cumsum(counts)[:-1]
        support = np.minimum(sizes, len(x)-sizes)
        cut = int(np.argmax(support))
        if support[cut] < min_leaf:
            continue
        a, b = mean.copy(), mean.copy()
        a[j], b[j] = values[cut:cut+2]
        yield j, a, b


def alternate(tree, x):
    """No access to y. One supported initial gap per column, then ordinary Lloyd."""
    proposals = []
    starts = 0
    for j, a, b in axis_seeds(x, tree.min_leaf):
        starts += 1
        for _ in range(tree.max_iter):
            right = tree.partition(x, a, b).astype(bool)
            if not right.any() or right.all():
                break
            na, nb = x[~right].mean(axis=0), x[right].mean(axis=0)
            stable = np.allclose(a, na) and np.allclose(b, nb)
            a, b = na, nb
            if stable:
                break
        side = tree.partition(x, a, b).astype(bool)
        size = smaller(side)
        if size < tree.min_leaf:
            continue
        sse = 0.
        for v in (x[~side], x[side]):
            sse += float(np.sum((v-v.mean(axis=0))**2))
        proposals.append((sse/len(x), size, j, a, b))
    info = dict(starts=starts, valid=len(proposals), chosen_axis=None, new_small=None,
                mse=None, outside_largest=None)
    if not proposals:
        # A vector with mass > n-min_leaf precludes any admissible deterministic split.
        z = np.ascontiguousarray(x)
        records = z.view(np.dtype((np.void, z.dtype.itemsize*z.shape[1]))).ravel()
        outside = len(z)-int(np.unique(records, return_counts=True)[1].max())
        info['outside_largest'] = outside
        info['state'] = ('indivisible' if outside < tree.min_leaf else
                         'no_axis' if not starts else 'no_valid')
        return None, info
    best = min(p[0] for p in proposals)
    mse, count, j, a, b = min((p for p in proposals if p[0] <= best+SSE_TOL),
                              key=lambda p: (-p[1], p[2]))
    info.update(chosen_axis=j, new_small=count, mse=mse, state='legal')
    return (a, b), info


class ProposalTree(BallTree):
    """Leave the base recursion, BIC, support/depth stops and routing untouched."""
    def fit(self, X, y=None):
        if self.purity_mode != 'bic' or y is None:
            raise ValueError('G1 requires the frozen supervised BIC model')
        self.proposals = []
        return super().fit(X, y)

    def _centres(self, subset):
        first = super()._centres(subset)
        n0 = smaller(self.partition(subset, *first))
        if n0 >= self.min_leaf:
            self.proposals.append(None)
            return first
        result, event = alternate(self, subset)
        event.update(n=len(subset), first_small=n0)
        self.proposals.append(event)
        return result if result is not None else first


def trace_refinement(old, new, before, after):
    """Replay the pre-order trace. Classify each old leaf once, descendants separately."""
    assert len(before) == len(after) and new.n_leaves >= old.n_leaves
    parent = np.full(new.n_leaves, -1, dtype=np.int64)
    parent[after] = before
    assert (parent >= 0).all() and np.array_equal(parent[after], before)
    counts = np.bincount(after, minlength=new.n_leaves)
    assert counts.min() >= new.min_leaf or new.n_leaves == 1
    sizes = np.zeros(len(new.nodes), dtype=np.int64)
    for pos in reversed(range(len(new.nodes))):
        node = new.nodes[pos]
        sizes[pos] = counts[node] if isinstance(node, int) else sizes[node[2]]+sizes[node[3]]
    history = iter(new.proposals)
    events = []
    reasons = [None]*old.n_leaves
    def walk(pos, old_pos, depth, prefix):
        item = new.nodes[pos]
        end = isinstance(item, int)
        prev = old.nodes[old_pos] if old_pos is not None else None
        orig_leaf = isinstance(prev, int)
        n = int(sizes[pos])
        observed = None
        if n < 2*new.min_leaf:
            state = 'size'
        elif depth >= new.max_depth:
            state = 'depth'
        else:
            observed = next(history)
            if observed is None:
                state = 'bic' if end else 'split'
            else:
                assert observed['n'] == n and observed['first_small'] < new.min_leaf
                state = observed['state']
                if state == 'legal':
                    state = 'rejected' if end else 'accepted'
                assert (state == 'accepted') == (not end)
                if not end:
                    assert observed['new_small'] == min(sizes[item[2]], sizes[item[3]])
                events.append(dict(observed, state=state, path=prefix, depth=depth,
                                   old_leaf=prev if orig_leaf else None))
        if orig_leaf:
            assert state in CATEGORIES
            reasons[prev] = state
        elif prev is not None:
            assert not end and observed is None
            assert np.array_equal(prev[0], item[0]) and np.array_equal(prev[1], item[1])
        if not end:
            for i in (2, 3):
                walk(item[i], prev[i] if prev is not None and not orig_leaf else None,
                     depth+1, prefix+str(i-2))
    walk(0, 0, 0, 'r')
    assert next(history, 'ok') == 'ok' and None not in reasons
    assert sum(1 for e in events if e['old_leaf'] is not None) == old.stops['no_split']
    assert sum(e['state'] in ('indivisible', 'no_axis', 'no_valid') for e in events) == new.stops['no_split']
    assert all(reasons.count(k) == old.stops[k] for k in ('size','depth','bic'))
    assert sum(new.stops.values()) == new.n_leaves
    assert all((reasons[i]=='accepted') == (n>1) for i,n in enumerate(np.bincount(parent)))
    return reasons, events, parent

