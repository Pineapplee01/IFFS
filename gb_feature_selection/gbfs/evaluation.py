"""Outer evaluation. Preserve the RF/LR/KNN/XGB settings from benchmark/eval_models.py."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.utils.class_weight import compute_sample_weight

from .selector import select
from .validation import prepare, evaluate

MODELS = ("RF", "LR", "KNN", "XGB")


def fit_predict(model, x, y, test, cols, seed):
    a = np.ascontiguousarray(x[:, cols])
    v = np.ascontiguousarray(test[:, cols])
    options = {}
    if model == "RF":
        clf = RandomForestClassifier(n_estimators=80, class_weight="balanced_subsample",
                                     random_state=seed, n_jobs=1)
    elif model == "LR":
        clf = LogisticRegression(max_iter=1500, class_weight="balanced", random_state=seed)
    elif model == "KNN":
        clf = KNeighborsClassifier(n_neighbors=5, algorithm="brute", n_jobs=1)
    elif model == "XGB":
        from xgboost import XGBClassifier
        clf = XGBClassifier(n_estimators=40, max_depth=4, learning_rate=.15,
                            tree_method="hist", max_bin=128, n_jobs=1, random_state=seed)
        options["sample_weight"] = compute_sample_weight("balanced", y)
    else:
        raise ValueError(f"Unknown detector: {model}")
    pred = clf.fit(a, y, **options).predict(v).astype(int)
    if model == "LR" and clf.n_iter_.max() >= clf.max_iter:
        raise RuntimeError("LR did not converge")
    return pred


def grid(raw, labels, folds, *, test_fold, seed, budgets, methods, models=("RF",),
         normal_label=None, swap=False):
    """One training path per method. Reuse exact column sets across comparisons."""
    raw, labels, folds = np.asarray(raw, dtype=float), np.asarray(labels), np.asarray(folds)
    if labels.shape != (len(raw),) or folds.shape != labels.shape:
        raise ValueError("Mismatched row counts")
    if set(np.unique(folds)) != {0, 1, 2} or test_fold not in (0, 1, 2):
        raise ValueError("Expected three predefined folds 0, 1, 2")
    if not budgets or len(set(budgets)) != len(budgets) or any(
            type(k) is not int or not 1 <= k <= raw.shape[1] for k in budgets):
        raise ValueError("Each budget must be a distinct integer within the field count")
    if not models or len(set(models)) != len(models) or set(models) - set(MODELS):
        raise ValueError(f"Choose distinct detectors from {MODELS}")
    if np.isinf(raw).any() or (raw < 0).any():
        raise ValueError("Expected nonnegative measurements or missing values")
    train = folds != test_fold
    classes, y = np.unique(labels[train], return_inverse=True)
    if not np.array_equal(classes, np.unique(labels[~train])):
        raise ValueError("Outer fold must contain the same classes as training")
    if normal_label is not None and normal_label not in classes.tolist():
        raise ValueError("Normal label is absent")
    orders, traces = select(raw[train], labels[train], folds[train], max(budgets), methods, seed)
    subsets = [(m, k, order[:k]) for m, order in orders.items() for k in budgets]
    swaps = []
    if swap:
        from .exchange import exchange
        new, swaps = exchange(raw[train], y, folds[train], seed, orders["GB_local"])
        subsets.append(("GB_local+swap", len(new), new))
    x, test = prepare(raw[train], raw[~train])
    target = np.searchsorted(classes, labels[~train])
    c = len(classes)
    results, cache = [], {}
    for method, k, order in subsets:
        cols = tuple(sorted(order))
        for model in models:
            if (model, cols) not in cache:
                pred = fit_predict(model, x, y, test, cols, seed)
                cm = np.bincount(c * target + pred, minlength=c*c).reshape(c, c)
                metrics = evaluate(cm)
                if normal_label is not None:
                    i = classes.tolist().index(normal_label)
                    recall = cm.diagonal() / cm.sum(axis=1)
                    metrics.update(far=1-recall[i], attack_recall=np.delete(recall, i).mean())
                cache[model, cols] = metrics
            results.append(dict(method=method, k=k, model=model, order=order,
                                **cache[model, cols]))
    return results, traces, swaps


def benchmark(raw, labels, folds, *, test_fold, seed, k, methods):
    """Backwards compatible single-budget RF interface."""
    rows, traces, _ = grid(raw, labels, folds, test_fold=test_fold, seed=seed,
                           budgets=[k], methods=methods)
    return {r["method"]: {key: value for key, value in r.items()
                           if key not in ("model", "method", "k")} for r in rows}, traces
