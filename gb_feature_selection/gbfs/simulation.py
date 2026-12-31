"""Basic fixture and the flow/XOR generators from truststudy/repro/synth.py."""
import numpy as np

from .information import discretize, mi
from .selector import select
from .validation import prepare


FIELDS = ("duration", "length", "count", "rate", "gap", "flag", "ratio", "size")


def fixture(seed=17101):
    rng = np.random.default_rng(seed)
    folds = np.repeat(np.arange(3), 300)
    x = rng.exponential(1, (len(folds), len(FIELDS)))
    context, flag = rng.integers(0, 2, (2, len(folds)))
    x[:, 0], x[:, 5] = context, flag
    # The flag separates two attack classes only within the second context.
    return x, context * (1 + flag), folds


def dataset(process,n,p,q,seed,stream):
    rng = np.random.default_rng(np.random.SeedSequence([seed,stream,165]))
    a,b,c,r = rng.integers(0,2,size=(4,n))
    near = a^(rng.random(n)<.03)
    if process=='mix':
        y = np.where(r==0,a|b,2+(a^b^c))
    elif process=='xor2':
        y = a^c
    elif process=='xor3':
        y = a^b^c
    else:
        a,b = rng.uniform(0,1,size=(2,n))
        y = np.where(a<=p,1+((b>.5)^c^(rng.random(n)<q)),0)
        near = a + rng.normal(0,.03,n)
    d={'A':a,'B':b,'C':c,'copy':a,'near':near}
    if process=='xor2': d.pop('B')
    for i in range(8):
        d[f'noise{i}'] = rng.integers(0,2,n) if i<4 else rng.uniform(0,1,n)
    names = np.random.default_rng(seed+99999).permutation(list(d)).tolist()
    return np.column_stack([d[k] for k in names]).astype('float32'),y.astype('int64'),names



def mechanism(cfg):
    """Compare known-anchor screening with autonomous selection and held-out RF."""
    from .selector import LOCAL, SPLIT, screen, shortlist
    from .validation import Review, evaluate
    from .evaluation import fit_predict
    from threadpoolctl import threadpool_limits

    rows = []
    for process in cfg["processes"]:
        if process not in ("flow", "mix", "xor2", "xor3"):
            raise ValueError("Unknown simulation process")
        for seed in cfg["seeds"]:
            args = process, cfg["n"], cfg["p"], cfg["q"], seed
            raw, y, names = dataset(*args, 0)
            test, truth, _ = dataset(*args, 1)
            # Near-copy noise can be negative. Clip it to the traffic measurement domain.
            raw, test = np.maximum(raw, 0).astype(float), np.maximum(test, 0).astype(float)
            groups = np.arange(len(y)) % 2
            anchors = tuple(names.index(a) for a in ("A", "B") if a in names)
            target = names.index("C")
            k = len(anchors) + 1
            with threadpool_limits(limits=1):
                orders, _ = select(raw, y, groups, k, cfg["methods"], seed)
                review = Review(raw, y, groups, seed)
                views = []
                for x, label, _, _ in review.inner:
                    z = discretize(x)
                    views.append((x, label, z, np.array([mi(col, label) for col in z.T])))
                x, t = prepare(raw, test)
                for method, order in orders.items():
                    if method == "MI":
                        gain = review.base
                    elif method in LOCAL + SPLIT:
                        gain = np.mean([screen(view, anchors, method) for view in views], axis=0)
                    else:
                        raise ValueError("Use MI or one of the matched six-candidate methods")
                    rank, short = shortlist(anchors, review.base, gain)
                    if method == "MI":
                        short, pick = rank[:1], rank[0]
                    else:
                        pick = max(short, key=lambda j: (
                            round(float(np.mean(review.validate(anchors+(j,)))), 12), -rank.index(j)))
                    pred = fit_predict("RF", x, y, t, tuple(sorted(order)), seed)
                    c = int(y.max()) + 1
                    cm = np.bincount(c*truth+pred, minlength=c*c).reshape(c, c)
                    rows.append(dict(process=process, seed=seed, method=method, k=k,
                        c_global_mi=review.base[target], c_score=gain[target],
                        c_rank=rank.index(target)+1, shortlisted=int(target in short),
                        fixed_hit=int(pick == target), free_hit=int(target in order),
                        complete=int(set(order) == set(anchors+(target,))),
                        auto_fields="|".join(names[j] for j in order),
                        macro_f1=evaluate(cm)["macro_f1"]))
    return rows
