"""Discrete mutual information and within-region gains, in bits."""
import numpy as np


def entropy(z):
    cnt = np.bincount(z)
    p = cnt[cnt > 0] / len(z)
    return -p @ np.log2(p)

def discretize(x):
    # Keep low-cardinality integer/boolean values. For ties use the unique
    # training quantiles as upper bounds, so a mass at zero is kept separate.
    out = []
    for col in x.T:
        levels = np.unique(col)
        cuts = levels[:-1] if len(levels) <= 5 else np.unique(np.quantile(col,[.2,.4,.6,.8]))
        out.append(np.searchsorted(cuts, col))
    return np.array(out, dtype=np.int64).T

def mi(a,b):
    return entropy(a)+entropy(b)-entropy(a*(b.max()+1)+b)


def local_gains(b,z,y):
    # H(Y|B)-H(Y|B,Z) = I((B,Z);Y)-I(B;Y)
    before=mi(b,y)
    return np.array([mi(b*(col.max()+1)+col,y)-before for col in z.T])
