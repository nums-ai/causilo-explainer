"""Estimate missing-value mass on training support from Causilo quantiles."""

import time

import numpy as np
import pandas as pd

from .contrasts import coordinates


def ordering(a, codes, k):
    """Order nominal levels along the leading axis of observed predictor centroids."""
    if k < 3:
        return np.arange(k)
    z = coordinates(a, a.iloc[:0])
    if z is None:
        return np.arange(k)
    z = np.nan_to_num(z)
    counts = np.bincount(codes)
    centers = (np.eye(k)[codes].T @ z) / (counts[:, None] + 5)
    axis = np.linalg.svd(centers * np.sqrt(counts[:, None]), full_matrices=False)[2][0]
    return np.argsort(np.argsort(centers @ axis))


def vacancy(a, b, labels):
    """Dampen previously occupied pairs only for densely sampled, near-unique designs."""
    k = int(labels.max()) + 1
    if k < 3 or k > 64:
        return None
    best = 0
    occupied = None
    for c in a:
        good = a[c].notna().to_numpy()
        if good.sum() < 100:
            continue
        unique, codes = np.unique(a[c].to_numpy()[good], return_inverse=True)
        count = len(unique)
        size = count * k
        if count < 3 or good.sum() < max(0.08 * size, 3 * count):
            continue
        pairs = np.bincount(codes * k + labels[good], minlength=size).reshape(count, k)
        repeats = 1 - np.count_nonzero(pairs) / good.sum()
        if repeats > 0.04 or good.sum() / size <= best:
            continue
        best = good.sum() / size
        idx = pd.Index(unique).get_indexer(b[c])
        occupied = (idx[:, None] >= 0) & (pairs[idx] > 0)
    return occupied


def posterior(values, levels, order, occupied):
    grid = levels if order is None else np.arange(len(order))
    breaks = grid[:-1] / 2 + grid[1:] / 2
    picks = np.searchsorted(breaks, values)
    if order is not None:
        picks = np.argsort(order)[picks]
    mass = np.zeros((len(values), len(levels)))
    np.add.at(mass, (np.arange(len(values))[:, None], picks), 1.0)
    if occupied is not None:
        mass[occupied] *= 0.05
    return mass / mass.sum(1, keepdims=True)


def impute(run, x, cats, cache):
    from causilo import CausiloRegressor

    contexts, queries, info = {}, {}, {}
    quantiles = ((np.arange(127) + 0.5) / 127).tolist()
    for j, c in enumerate(x):
        seen = x[c].notna()
        if seen.all() or x[c].nunique() < 2:
            continue
        z = x.drop(columns=c)
        a, b = z.loc[seen], z.loc[~seen]
        observed = x.loc[seen, c].to_numpy(float)
        levels, codes = np.unique(observed, return_inverse=True)
        order = ordering(a, codes, len(levels)) if j in cats else None
        y = order[codes] if order is not None else observed
        contexts[c] = (a, pd.Series(y, index=a.index))
        queries[c] = dict(X=b, output_type="quantiles", quantiles=quantiles)
        info[c] = (j, levels, order, vacancy(a, b, codes))
    options = run.backend("regression").model_options
    if "quantiles" not in cache:
        cache["quantiles"] = CausiloRegressor(**options)
    model = cache["quantiles"]
    t = time.perf_counter()
    model.fit_batched(contexts)
    run.fit += time.perf_counter() - t
    result = {}
    for c, values in model.predict_batched(queries).items():
        j, levels, order, occupied = info[c]
        p = posterior(values, levels, order, occupied)
        result[j] = p if j in cats or len(levels) <= 10 else p @ levels
    return result
