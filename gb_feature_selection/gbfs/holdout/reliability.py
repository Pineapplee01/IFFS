"""Grouped predictive checks for P1 trees. All decisions use training observations."""
import numpy as np
from gbfs.balls import BallTree, bic_improvement


def halves(groups, seed):
    ids, inv = np.unique(groups, return_inverse=True)
    return (np.random.default_rng(seed).permutation(len(ids)) % 2)[inv.ravel()]


def contributions(g, x, y, m, half=None, classes=None):
    """Per-leaf bits per cohort row. Cross-predict with a parent-centred prior."""
    c = int(y.max()+1) if classes is None else classes
    b = int(x.max())+1
    index = (g*b + x)*c+y
    if half is None:
        a = np.bincount(index, minlength=m*b*c).reshape(m,b,c).astype(float)
        n = a.sum(2, keepdims=True)
        parent = a.sum(1, keepdims=True)
        ratio = a*parent.sum(2,keepdims=True)/np.maximum(n*parent,1)
        return (a*np.log2(np.maximum(ratio,1e-100))).sum((1,2))/len(y)
    a = np.bincount(half*(m*b*c)+index,minlength=2*m*b*c).reshape(2,m,b,c)
    parent = a.sum(2,keepdims=True)
    base = (parent+.5)/(parent.sum(3,keepdims=True)+.5*c)
    # Empty predictor bins revert exactly to the leaf class distribution.
    cond = (a+.5*c*base)/(a.sum(3,keepdims=True)+.5*c)
    return (a[::-1]*np.log2(cond/base)).sum((2,3))/np.maximum(1,a[::-1].sum((1,2,3)))[:,None]


class CheckedTree(BallTree):
    """Compare Lloyd with axis splits at distribution gaps. Retain routable centres."""
    def fit_checked(self, X, y, half, guard):
        self.nodes, self.n_leaves, self.stops = [], 0, {}
        self.axes = 0

        def grow(ids, depth):
            pos = len(self.nodes)
            self.nodes.append(None)

            def end(reason):
                self.stops[reason] = self.stops.get(reason,0)+1
                self.nodes[pos] = self.n_leaves
                self.n_leaves += 1
                return pos

            if len(ids) < 2*self.min_leaf or depth >= self.max_depth:
                return end('size_or_depth')
            v, target = X[ids], y[ids]
            if target.min()==target.max():
                return end('pure')
            opts = [self._centres(v)]
            for j,col in enumerate(v.T):
                values, counts = np.unique(col,return_counts=True)
                if len(values)<2:
                    continue
                mid = np.argmin(abs(counts.cumsum()[:-1]-len(ids)/2))
                for cut in sorted({0,int(mid)}):
                    # Construct a hyperplane halfway between adjacent observed values.
                    a = np.zeros(v.shape[1])
                    b = a.copy()
                    a[j],b[j] = values[cut:cut+2]
                    opts.append((a,b))
            best = None
            for i,(a,b) in enumerate(opts):
                side = self.partition(v,a,b).astype(bool)
                n = int(side.sum())
                if min(n,len(ids)-n)<self.min_leaf:
                    continue
                value = bic_improvement(target,side)
                if best is None or value>best[0]+1e-10:
                    best = value,i,a,b,side
            if best is None:
                return end('support')
            value,i,a,b,side = best
            if value<=np.log2(len(opts)):
                return end('penalized_bic')
            if guard=='hard':
                h = half[ids]
                if np.bincount(2*h+side,minlength=4).min()<8:
                    return end('half_support')
                gain = contributions(np.zeros(len(ids),int),side.astype(int),target,1,h,
                                     int(y.max()+1))
                if gain.min()<=0:
                    return end('predictive')
            self.axes += int(i>0)
            left = grow(ids[~side],depth+1)
            right = grow(ids[side],depth+1)
            self.nodes[pos] = (a,b,left,right)
            if guard=='terminal' and isinstance(self.nodes[left],int) and isinstance(self.nodes[right],int):
                h = half[ids]
                if (np.bincount(2*h+side,minlength=4).min()<8 or
                    contributions(np.zeros(len(ids),int),side.astype(int),target,1,h,
                                  int(y.max()+1)).min()<=0):
                    # Mark original terminal pairs only. No cascading collapses.
                    self.merge[self.nodes[right]] = self.nodes[left]
            return pos

        self.merge = {}
        grow(np.arange(len(y)),0)
        if self.merge:
            leaves = np.arange(self.n_leaves)
            for child,parent in self.merge.items():
                leaves[child] = parent
            _,codes = np.unique(leaves,return_inverse=True)
            self.nodes = [int(codes[v]) if isinstance(v,int) else v for v in self.nodes]
            self.n_leaves -= len(self.merge)
        return self


def reliable_scores(q,y,g,ix,half,groups):
    """Shrink unreliable bits in proportion to local complexity / group support."""
    m = int(g.max())+1
    pairs,sizes = np.unique(g*(int(groups.max())+1)+groups,return_counts=True)
    eff = np.bincount(g).astype(float)**2/np.bincount(
        pairs//(int(groups.max())+1),weights=sizes.astype(float)**2)
    classes = int(y.max()+1)
    ny = (np.bincount(g*classes+y,minlength=m*classes).reshape(m,classes)>0).sum(1)
    scores = np.full(len(q),-np.inf)
    evidence = {}
    for j,x in enumerate(q):
        if j in ix:
            continue
        pair = contributions(g,x,y,m,half)
        b = int(x.max())+1
        nx = (np.bincount(g*b+x,minlength=m*b).reshape(m,b)>0).sum(1)
        df = (nx-1)*(ny-1)
        empirical = contributions(g,x,y,m)
        repeat = np.minimum(empirical,np.maximum(0,pair.min(0)))
        weights = (eff*empirical+df*repeat)/(eff+df)
        evidence[j] = (weights,eff)
        scores[j] = weights.sum()
    return scores,evidence
