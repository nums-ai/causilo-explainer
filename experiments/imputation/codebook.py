"""Quantize continuous targets by distortion and split frequent nominal levels."""

import time

import numpy as np
import pandas as pd


def quantize(values, limit=10):
    levels, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    if len(levels) <= limit:
        return levels, inverse
    # Choose the split with largest reduction of within-bin squared error.
    groups = [(0, len(levels))]
    while len(groups) < limit:
        best = None
        for lo, hi in groups:
            if hi - lo <= 1:
                continue
            mass = np.cumsum(counts[lo:hi])
            total = np.cumsum(levels[lo:hi] * counts[lo:hi])
            left = mass[:-1]
            right = mass[-1] - left
            delta = total[:-1] / left - (total[-1] - total[:-1]) / right
            gain = left * right / mass[-1] * delta**2
            gain[(left < 3) | (right < 3)] = 0
            k = int(gain.argmax())
            if gain[k] > 0 and (best is None or gain[k] > best[0]):
                best = gain[k], lo, hi, lo + k + 1
        if best is None:
            break
        _, lo, hi, mid = best
        groups.remove((lo, hi))
        groups.extend([(lo, mid), (mid, hi)])
    centers = []
    codes = np.empty(len(levels), int)
    for i, (lo, hi) in enumerate(sorted(groups)):
        centers.append(np.average(levels[lo:hi], weights=counts[lo:hi]))
        codes[lo:hi] = i
    return np.array(centers), codes[inverse]


def override(values, order, head):
    result = values.astype(float)
    if not head:
        return result
    [(k, prob)] = head.items()
    i = np.flatnonzero(order == k).item()
    rest = np.arange(len(order)) != i
    other = result[:, rest].clip(min=1e-10)
    result[:, rest] = other * ((1 - prob) / other.sum(1))[:, None]
    result[:, i] = prob
    return result


def estimate(run, x, cats, cache, *, compact=False):
    from causilo import CausiloClassifier

    contexts, queries, info = {}, {}, {}
    for j, c in enumerate(x):
        seen = x[c].notna()
        if seen.all() or x[c].nunique() < 2:
            continue
        z = x.drop(columns=c)
        a, b = z.loc[seen], z.loc[~seen]
        observed = x.loc[seen, c].to_numpy(float)
        levels, codes, counts = np.unique(observed, return_inverse=True, return_counts=True)
        if j not in cats:
            centers, labels = quantize(observed)
            if len(centers) < 2:
                centers, labels = levels, codes
            info[j] = (centers, [])
        else:
            labels = codes
            top = np.argsort(-counts)[: 1 if compact else 2] if len(levels) > 2 else []
            info[j] = (levels, top)
            for k in top:
                key = f"binary_{j}_{k}"
                contexts[key] = (a, pd.Series((labels == k).astype(int), index=a.index))
                queries[key] = b
            if compact:
                continue
        contexts[c] = (a, pd.Series(labels, index=a.index))
        queries[c] = b
    if not contexts:
        return {j: {} for j in info}
    options = run.backend("classification", seed=137).model_options
    if "codes" not in cache:
        cache["codes"] = CausiloClassifier(**options)
    model = cache["codes"]
    start = time.perf_counter()
    model.fit_batched(contexts)
    run.fit += time.perf_counter() - start
    probs = {
        key: v[:, np.argsort(model.classes_batched_[key])].astype(float)
        for key, v in model.predict_proba_batched(queries).items()
    }
    out = {}
    for j, (centers, top) in info.items():
        if compact and j in cats:
            out[j] = {k: probs[f"binary_{j}_{k}"][:, 1] for k in top}
            continue
        p = probs[x.columns[j]]
        if j in cats:
            for k in top:
                p[:, k] = probs[f"binary_{j}_{k}"][:, 1]
            out[j] = p / p.sum(1, keepdims=True)
        else:
            out[j] = p if x.iloc[:, j].nunique() <= 10 else p @ centers
    return out
