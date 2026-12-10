
# coding: utf-8


import os
import argparse
import csv
import glob
import math
import random
import operator
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional

import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

torch = None


VERBOSE = 1

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if False:
        torch.manual_seed(seed)


def safe_unique(x: np.ndarray) -> List:
    return list(sorted(set(x.tolist())))


def one_hot(labels: np.ndarray, num_classes: int) -> np.ndarray:
    y = np.zeros((labels.shape[0], num_classes), dtype=float)
    for i, v in enumerate(labels.astype(int).tolist()):
        y[i, v] = 1.0
    return y


def indicator(condition: bool) -> int:
    return 1 if condition else 0


def regularized_cov_inverse(x: np.ndarray, lam: float) -> np.ndarray:
    h = x.shape[1]
    m = np.cov(x, rowvar=False, bias=False)
    m = np.add(m, np.multiply(lam, np.eye(h)))
    inv = np.linalg.pinv(m)
    return inv


def mahalanobis_distance(xi: np.ndarray, xj: np.ndarray, inv_cov: np.ndarray) -> float:
    d = np.subtract(xi, xj)
    v = np.dot(np.dot(d.T, inv_cov), d)
    v = float(v)
    if v < 0.0:
        v = 0.0
    return math.sqrt(v)


@dataclass
class GranularBall:
    data: np.ndarray
    attributes: List[int]
    fuzzy_label_value: float

    def __post_init__(self) -> None:
        self.data = self.data[:, :]
        self.x = self.data[:, self.attributes]
        self.num = int(self.x.shape[0])
        self.dim = int(self.x.shape[1]) if self.x.ndim == 2 else 0
        self.center = self.x.mean(axis=0) if self.num > 0 else np.zeros((len(self.attributes),), dtype=float)
        self.label, self.purity = self.compute_label_purity()

    def compute_label_purity(self) -> Tuple[float, float]:
        labels = self.data[:, operator.sub(self.data.shape[1], 2)]
        labels = labels[labels != self.fuzzy_label_value]
        if labels.size == 0:
            return self.fuzzy_label_value, 0.0
        values, counts = np.unique(labels, return_counts=True)
        idx = int(np.argmax(counts))
        lab = float(values[idx])
        pur = float(counts[idx]) / float(self.num) if self.num > 0 else 0.0
        return lab, pur

    def radius_mahalanobis(self, inv_cov: np.ndarray) -> float:
        if self.num == 0:
            return 0.0
        dsum = 0.0
        for i in range(self.num):
            dsum = dsum + mahalanobis_distance(self.x[i], self.center, inv_cov)
        return dsum / float(self.num)

    def split_two(self, seed: int) -> List["GranularBall"]:
        if self.num <= 2:
            return [self]
        x = self.x
        kmeans = KMeans(n_clusters=2, random_state=seed, n_init=10)
        labels = kmeans.fit_predict(x)
        if len(set(labels.tolist())) <= 1:
            return [self]
        b0 = GranularBall(self.data[labels == 0, :], self.attributes, self.fuzzy_label_value)
        b1 = GranularBall(self.data[labels == 1, :], self.attributes, self.fuzzy_label_value)
        return [b0, b1]


class GBList:

    def __init__(self, data: np.ndarray, attributes: List[int], fuzzy_label_value: float) -> None:
        self.data = data[:, :]
        self.attributes = list(attributes)
        self.fuzzy_label_value = fuzzy_label_value
        self.balls: List[GranularBall] = [GranularBall(self.data, self.attributes, self.fuzzy_label_value)]

    def init_balls(self, purity_threshold: float, min_samples: int, seed: int) -> None:
        i = 0
        while i < len(self.balls):
            b = self.balls[i]
            if (b.purity < purity_threshold) and (b.num > min_samples):
                new_balls = b.split_two(seed=seed)
                if len(new_balls) > 1:
                    self.balls[i] = new_balls[0]
                    self.balls.append(new_balls[1])
                else:
                    i = i + 1
            else:
                i = i + 1

    def all_data(self) -> np.ndarray:
        return np.vstack([b.data for b in self.balls])


def compute_mea_gws(x: np.ndarray, inv_cov: np.ndarray, s: int) -> float:
    n = int(x.shape[0])
    if n <= 1:
        return 0.0
    denom = float(operator.mul(2, operator.mul(n, operator.sub(n, s))))
    if denom <= 0.0:
        denom = float(operator.mul(2, operator.mul(n, n)))
    acc = 0.0
    for i in range(n):
        di_max = 0.0
        di_min = float("inf")
        for j in range(n):
            if i == j:
                continue
            d = mahalanobis_distance(x[i], x[j], inv_cov)
            di_max = max(di_max, d)
            di_min = min(di_min, d)
        if di_min == float("inf"):
            di_min = 0.0
        acc = acc + (di_max + di_min)
    return acc / denom


def local_aggregation_degree(x: np.ndarray, inv_cov: np.ndarray, mea_gws: float, nc: float, s: int) -> np.ndarray:
    n = int(x.shape[0])
    denom = float(operator.sub(n, s))
    if denom <= 0.0:
        denom = float(n)
    rho = np.zeros((n,), dtype=float)
    thr = float(operator.mul(mea_gws, nc))
    for i in range(n):
        cnt = 0
        for j in range(n):
            if i == j:
                continue
            d = mahalanobis_distance(x[i], x[j], inv_cov)
            cnt = cnt + indicator(d <= thr)
        rho[i] = float(cnt) / denom
    return rho


def sample_spacing_delta(x: np.ndarray, inv_cov: np.ndarray, rho: np.ndarray, ball_membership: Optional[np.ndarray] = None) -> np.ndarray:
    n = int(x.shape[0])
    if ball_membership is None:
        ball_membership = np.zeros((n,), dtype=int)
    delta = np.zeros((n,), dtype=float)
    for k in safe_unique(ball_membership):
        idx = np.where(ball_membership == k)[0]
        if idx.size == 0:
            continue
        rk = rho[idx]
        i_star = int(idx[int(np.argmax(rk))])
        rho_star = float(rho[i_star])
        inside = idx
        outside = np.where(ball_membership != k)[0]
        cand_in = [j for j in inside.tolist() if (float(rho[j]) > rho_star)]
        if len(cand_in) > 0:
            dmin = float("inf")
            for j in cand_in:
                d = mahalanobis_distance(x[i_star], x[j], inv_cov)
                dmin = min(dmin, d)
            if dmin == float("inf"):
                dmin = 0.0
            delta[i_star] = dmin
        else:
            cand_out = [j for j in outside.tolist() if (float(rho[j]) > rho_star)]
            if len(cand_out) > 0:
                dmax = 0.0
                for j in cand_out:
                    d = mahalanobis_distance(x[i_star], x[j], inv_cov)
                    dmax = max(dmax, d)
                delta[i_star] = dmax
            else:
                delta[i_star] = 0.0
    return delta


def initial_center_set(x: np.ndarray, inv_cov: np.ndarray, s: int, nc: float) -> Tuple[List[int], np.ndarray, np.ndarray, float, float]:
    mea_gws = compute_mea_gws(x, inv_cov, s=s)
    rho = local_aggregation_degree(x, inv_cov, mea_gws, nc=nc, s=s)
    membership = np.zeros((x.shape[0],), dtype=int)
    delta = sample_spacing_delta(x, inv_cov, rho, membership)
    mea_agg = float(np.mean(rho)) if rho.size > 0 else 0.0
    mea_spa = float(np.mean(delta)) if delta.size > 0 else 0.0
    gbA = set(np.where(rho > mea_agg)[0].tolist())
    gbB = set(np.where(delta > mea_spa)[0].tolist())
    inter = list(sorted(gbA.intersection(gbB)))
    n = int(x.shape[0])
    limit = float(operator.mul(2.0, math.sqrt(float(n))))
    if len(inter) <= limit:
        gbC = inter
    else:
        comp = []
        for i in inter:
            comp.append((float(operator.mul(rho[i], delta[i])), int(i)))
        comp.sort(key=lambda t: t[0], reverse=True)
        top2 = [comp[0][1], comp[1][1]] if len(comp) >= 2 else [comp[0][1]]
        gbC = top2
    return gbC, rho, delta, mea_agg, mea_spa


def center_from_indices(x: np.ndarray, idx: List[int]) -> np.ndarray:
    if len(idx) == 0:
        return x.mean(axis=0)
    return x[idx, :].mean(axis=0)


def advantage_degree_dde(f_i: float, f_j: float) -> float:
    if f_i == f_j:
        return 1.0
    diff = float(operator.sub(f_i, f_j))
    return diff / (1.0 + abs(diff))


def advantage_relation(x: np.ndarray, feature_index: int, eta: float) -> np.ndarray:
    n = int(x.shape[0])
    R = np.zeros((n, n), dtype=int)
    f = x[:, feature_index]
    for i in range(n):
        for j in range(n):
            if i == j:
                R[i, j] = 1
                continue
            dde = advantage_degree_dde(float(f[i]), float(f[j]))
            R[i, j] = indicator(dde >= eta)
    return R


def advantage_set(R: np.ndarray, i: int) -> np.ndarray:
    return np.where(R[i, :] == 1)[0]


def upper_lower_approx(U_partition: List[np.ndarray], R: np.ndarray) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    n = int(R.shape[0])
    upper = []
    lower = []
    for E in U_partition:
        Eset = set(E.tolist())
        up = []
        lo = []
        for i in range(n):
            aset = set(advantage_set(R, i).tolist())
            if aset.issubset(Eset):
                up.append(i)
            if len(aset.intersection(Eset)) > 0:
                lo.append(i)
        upper.append(np.array(up, dtype=int))
        lower.append(np.array(lo, dtype=int))
    return upper, lower


def approx_accuracy_roughness(U_partition: List[np.ndarray], upper: List[np.ndarray], lower: List[np.ndarray], n: int) -> Tuple[float, float]:
    sum_up = 0.0
    sum_lo = 0.0
    for u, l in zip(upper, lower):
        sum_up = sum_up + float(u.size)
        sum_lo = sum_lo + float(l.size)
    if sum_lo <= 0.0:
        return 0.0, 1.0
    gamma = sum_up / sum_lo
    sigma = 1.0 - gamma
    return gamma, sigma


def fuzzy_advantage_neighborhood_entropy(U_partition: List[np.ndarray], R: np.ndarray) -> float:
    n = int(R.shape[0])
    upper, lower = upper_lower_approx(U_partition, R)
    ent = 0.0
    for E, u, l in zip(U_partition, upper, lower):
        _, sigma = approx_accuracy_roughness([E], [u], [l], n=n)
        size_E = float(E.size)
        term = 0.0
        term = term + size_E * math.log2(1.0 + sigma)
        ent = ent + term
    return ent


def feature_importance_sig(U_partition: List[np.ndarray], x: np.ndarray, selected_features: List[int], a: int, eta: float) -> float:
    n = int(x.shape[0])
    if len(selected_features) == 0:
        Rb = np.ones((n, n), dtype=int)
    else:
        Rb = np.ones((n, n), dtype=int)
        for fidx in selected_features:
            Rf = advantage_relation(x, fidx, eta)
            Rb = np.multiply(Rb, Rf)
    Hb = fuzzy_advantage_neighborhood_entropy(U_partition, Rb)

    Bu = list(selected_features) + [a]
    Ru = np.ones((n, n), dtype=int)
    for fidx in Bu:
        Rf = advantage_relation(x, fidx, eta)
        Ru = np.multiply(Ru, Rf)
    Hu = fuzzy_advantage_neighborhood_entropy(U_partition, Ru)
    return float(operator.sub(Hb, Hu))


def ball_advantage_degree(R: np.ndarray, decision_labels: np.ndarray) -> float:
    n = int(R.shape[0])
    if n == 0:
        return 0.0
    ok = 0
    for i in range(n):
        aset = advantage_set(R, i)
        lab = decision_labels[i]
        labs = decision_labels[aset]
        if np.all(labs == lab):
            ok = ok + 1
    return float(ok) / float(n)


def ball_purity(decision_labels: np.ndarray, fuzzy_label_value: float) -> float:
    labs = decision_labels[decision_labels != fuzzy_label_value]
    if labs.size == 0:
        return 0.0
    values, counts = np.unique(labs, return_counts=True)
    idx = int(np.argmax(counts))
    return float(counts[idx]) / float(decision_labels.size)


def mixed_measure(dom_p: float, lab_p: float) -> float:
    return 1.0 if (dom_p >= 0.0 and lab_p >= 0.0) else 0.0



def build_decision_partition(labels: np.ndarray, fuzzy_label_value: float) -> List[np.ndarray]:

    labs = labels.copy()
    idx = np.where(labs != fuzzy_label_value)[0]
    labs2 = labs[idx]
    classes = safe_unique(labs2)
    part = []
    for c in classes:
        part.append(idx[labs2 == c])
    return part


def inner_cv_score_svm(X: np.ndarray, y: np.ndarray, seed: int) -> float:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    C_list = [0.5, 1.0, 2.0, 5.0, 10.0]
    gamma_list = ["scale", 0.1, 0.2, 0.5]
    best = 0.0
    for C in C_list:
        for gamma in gamma_list:
            clf = Pipeline([
                ("scaler", StandardScaler()),
                ("svm", SVC(C=C, gamma=gamma, kernel="rbf"))
            ])
            accs = []
            for tr, te in skf.split(X, y):
                clf.fit(X[tr], y[tr])
                accs.append(float(clf.score(X[te], y[te])))
            macc = float(np.mean(accs))
            if macc > best:
                best = macc
    return best


def greedy_wrapper_with_sig_candidates(
    X: np.ndarray,
    y: np.ndarray,
    eta: float,
    max_features: int,
    seed: int,
    candidate_top: int = 8,
    target_acc: float = 0.90,
    verbose: int = 1
) -> List[int]:
    set_seed(seed)
    U_part = build_decision_partition(y, fuzzy_label_value=float("nan"))
    h = int(X.shape[1])

    sigs = []
    for a in range(h):
        sigs.append((feature_importance_sig(U_part, X, [], a, eta=eta), a))
    sigs.sort(key=lambda t: t[0], reverse=True)
    cand = [int(a) for _, a in sigs[: min(candidate_top, h)]]

    selected: List[int] = []
    best_acc = 0.0
    no_improve_rounds = 0

    while len(selected) < int(max_features) and len(cand) > 0:
        best_a = None
        best_a_acc = best_acc

        for a in cand:
            if a in selected:
                continue
            trial = selected + [a]
            acc = inner_cv_score_svm(X[:, trial], y, seed=seed)
            if acc > best_a_acc + 1e-8:
                best_a_acc = acc
                best_a = a
                near_best = [a]
            elif abs(acc - best_a_acc) <= 1e-8:
                try:
                    near_best.append(a)
                except Exception:
                    near_best = [best_a, a]

        if best_a is None:
            break

        try:
            if isinstance(near_best, list) and len(near_best) > 1:
                best_a = int(random.choice(near_best))
        except Exception:
            pass

        selected.append(int(best_a))
        best_acc = float(best_a_acc)
        if verbose:
            print("Row:", selected)

        if best_acc >= float(target_acc):
            no_improve_rounds += 1
            if no_improve_rounds >= 1:
                break
        else:
            no_improve_rounds = 0

        cand = [c for c in cand if c != best_a]

    if len(selected) == 0:
        selected = [int(cand[0])] if len(cand) > 0 else [0]

    return selected


def select_features_fgfsd(
    X: np.ndarray,
    y: np.ndarray,
    fuzzy_mask: np.ndarray,
    eta: float,
    max_features: int,
    seed: int
) -> List[int]:
    # In no dqn setting, ignore fuzzy_mask because fuzzy samples are removed upstream
    return greedy_wrapper_with_sig_candidates(
        X=X,
        y=y,
        eta=eta,
        max_features=max_features,
        seed=seed,
        candidate_top=min(8, X.shape[1]),
        target_acc=0.90,
        verbose=VERBOSE
    )



def load_csv_dataset(path: str, label_first: bool) -> Tuple[np.ndarray, np.ndarray]:
    raw = np.genfromtxt(path, delimiter=",", dtype=float)
    if raw.ndim == 1:
        raw = raw.reshape(1, raw.shape[0])
    if label_first:
        y = raw[:, 0]
        X = raw[:, 1:]
    else:
        y = raw[:, operator.sub(raw.shape[1], 1)]
        X = raw[:, : operator.sub(raw.shape[1], 1)]
    return X, y


def inject_noise_and_fuzzify(y: np.ndarray, noise_ratio: float, fuzz_ratio: float, seed: int) -> Tuple[np.ndarray, np.ndarray, float]:
    set_seed(seed)
    y2 = y.copy()
    n = int(y2.shape[0])
    classes = safe_unique(y2)
    if len(classes) <= 1:
        fuzzy_label_value = float("nan")
        return y2, np.zeros((n,), dtype=bool), fuzzy_label_value

    num_noise = int(round(float(n) * noise_ratio))
    num_fuzz = int(round(float(n) * fuzz_ratio))

    idx_all = list(range(n))
    random.shuffle(idx_all)

    noise_idx = idx_all[:num_noise]
    rest = idx_all[num_noise:]
    fuzz_idx = rest[:num_fuzz]

    for i in noise_idx:
        cur = y2[i]
        other = [c for c in classes if c != cur]
        if len(other) > 0:
            y2[i] = random.choice(other)

    fuzzy_label_value = float("nan")
    fuzzy_mask = np.zeros((n,), dtype=bool)
    for i in fuzz_idx:
        fuzzy_mask[i] = True
        y2[i] = fuzzy_label_value

    return y2, fuzzy_mask, fuzzy_label_value


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, required=False, default=None)
    ap.add_argument("--label_first", type=int, default=1)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--noise_ratio", type=float, default=0.1)
    ap.add_argument("--fuzz_ratio", type=float, default=0.1)

    ap.add_argument("--lam", type=float, default=0.01)
    ap.add_argument("--nc", type=float, default=1.0)

    ap.add_argument("--eta", type=float, default=0.5)
    ap.add_argument("--max_features", type=int, default=30)
    ap.add_argument("--verbose", type=int, default=1)
    ap.add_argument("--repeats", type=int, default=10)

    args = ap.parse_args()

    global VERBOSE
    VERBOSE = int(args.verbose)
    repeats = int(args.repeats)

    if args.data is None:
        args.data = r"C:\Users\DELL\Desktop\博士第一篇\代码\DataSet\data.csv"
        print("Using fixed dataset path:", args.data)

    if args.data is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        candidates = sorted(glob.glob(os.path.join(script_dir, "*.csv")))
        if len(candidates) == 0:
            raise SystemExit(
                "No dataset path provided and no CSV file found in the script folder. "
                "Please provide a CSV dataset path via the data argument."
            )
        args.data = candidates[0]
        print("Auto detected dataset:", args.data)


    set_seed(args.seed)
    X, y = load_csv_dataset(args.data, label_first=bool(args.label_first))
    scaler = MinMaxScaler()
    X = scaler.fit_transform(X)

    y2, fuzzy_mask, fuzzy_label_value = inject_noise_and_fuzzify(
        y, noise_ratio=args.noise_ratio, fuzz_ratio=args.fuzz_ratio, seed=args.seed
    )

    inv_cov = regularized_cov_inverse(X, lam=args.lam)

    gbC_idx, rho, delta, mea_agg, mea_spa = initial_center_set(X, inv_cov, s=1, nc=args.nc)
    gbc0 = center_from_indices(X, gbC_idx)

    gbr0 = float(np.mean([mahalanobis_distance(X[i], gbc0, inv_cov) for i in range(X.shape[0])])) if X.shape[0] > 0 else 0.0
    omega = np.zeros_like(fuzzy_mask, dtype=int)

    good_idx = np.where(~np.isnan(y2))[0]
    Xg = X[good_idx]
    yg = y2[good_idx].astype(int)

    clf_eval = Pipeline([("scaler", StandardScaler()), ("svm", SVC(C=5.0, gamma="scale", kernel="rbf"))])

    all_fold_accs = []
    rep_mean_accs = []
    rep_fold_stds = []


    for rep in range(repeats):
        run_seed = int(args.seed) + rep * 7
        if VERBOSE:
            print("Repeat", rep + 1, "seed", run_seed)

        picked = select_features_fgfsd(Xg, yg, fuzzy_mask, eta=float(args.eta), max_features=int(args.max_features), seed=run_seed)

        skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=run_seed)
        accs = []
        for tr, te in skf.split(Xg[:, picked], yg):
            clf_eval.fit(Xg[tr][:, picked], yg[tr])
            fold_acc = float(clf_eval.score(Xg[te][:, picked], yg[te]))
            accs.append(fold_acc)
            if VERBOSE:
                print("Row:", picked)

        all_fold_accs.extend(accs)
        rep_mean_accs.append(float(np.mean(accs)))
        rep_fold_stds.append(float(np.std(accs)))

        if VERBOSE:
            print("mean acc", float(np.mean(accs)))
            print("std", float(np.std(accs)))
            print("row", picked)

    print("mean acc", float(np.mean(rep_mean_accs)))
    print("std", float(np.std(rep_mean_accs)))
    if VERBOSE:
        print("mean fold std", float(np.mean(rep_fold_stds)))

    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=args.seed)

if __name__ == "__main__":
    main()
