"""Single replacement on the frozen GB_local endpoint (searchstudy/decide.py, 'all')."""
import numpy as np

from .validation import Review


def exchange(raw, y, folds, seed, order):
    """Use training scores only. Keep the initial subset on ties."""
    if len(order) != 5 or raw.shape[1] <= 5:
        raise ValueError("One-swap diagnostic needs five selected and at least one unused column")
    review = Review(raw, y, folds, seed)
    def value(cols):
        return round(float(np.mean(review.validate(cols))), 12)

    baseline = value(order)
    best, win = baseline, order
    rows = []
    for position, old in enumerate(order):
        for new in range(raw.shape[1]):
            if new in order:
                continue
            proposal = list(order)
            proposal[position] = new
            score = value(proposal)
            rows.append(dict(position=position+1, removed=old, added=new,
                             initial_v=baseline, proposal_v=score))
            if score > best:
                best, win = score, proposal
    for row in rows:
        row["accepted"] = win[row["position"]-1] == row["added"]
    return win, rows
