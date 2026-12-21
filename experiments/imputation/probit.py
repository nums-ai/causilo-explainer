"""Predict class intervals using training-only continuous ranks."""

import time

import numpy as np
import pandas as pd

from .contrasts import coordinates
from .support import ordering


def transform(x, y):
    from scipy.special import ndtri
    from scipy.stats import rankdata

    if not x.index.equals(y.index) or y.isna().any() or y.nunique() < 2:
        raise ValueError("Expected aligned observed training labels")
    levels, code = np.unique(y, return_inverse=True)
    order = ordering(x, code, len(levels))
    tags = order[code]
    counts = np.bincount(tags)
    edges = np.r_[0, counts.cumsum()]
    center = ndtri((edges[:-1] + 0.5 * counts) / len(tags))
    z = coordinates(x, x.iloc[:0])
    score = np.zeros(len(y))
    if z is not None:
        z = np.nan_to_num(z)
        # Within each label, rank by a smoothed projection of its predictors.
        direction = np.linalg.solve(
            z.T @ z + np.eye(z.shape[1]) * max(10, 0.02 * len(z)), z.T @ center[tags]
        )
        score = z @ direction
    latent = np.empty(len(y))
    for i in range(len(levels)):
        rows = tags == i
        latent[rows] = ndtri((edges[i] + rankdata(score[rows]) - 0.5) / len(y))
    return pd.Series(latent, index=x.index), (ndtri(edges[1:-1] / len(y)), order)


def decode(values, edges, order):
    labels = np.searchsorted(edges, values)
    freq = np.zeros((len(labels), len(order)))
    np.add.at(freq, (np.arange(len(labels))[:, None], labels), 1.0)
    return freq[:, order] / labels.shape[1]


def batch(run, contexts, queries, cache):
    from causilo import CausiloRegressor

    if not contexts:
        return {}
    specs = {}
    inputs = {}
    quantiles = ((np.arange(127) + 0.5) / 127).tolist()
    request = {}
    for key, (x, y) in contexts.items():
        latent, specs[key] = transform(x, y)
        inputs[key] = x, latent
        request[key] = dict(X=queries[key], output_type="quantiles", quantiles=quantiles)
    opts = run.backend("regression").model_options
    if "regression" not in cache:
        cache["regression"] = CausiloRegressor(**opts)
    model = cache["regression"]
    start = time.perf_counter()
    model.fit_batched(inputs)
    run.fit += time.perf_counter() - start
    return {key: decode(v, *specs[key]) for key, v in model.predict_batched(request).items()}


def mix(p, q):
    return {
        k: p + w * (q - p)
        for k, w in (("original", 0.0), ("light", 0.10), ("quarter", 0.25), ("half", 0.5))
    }


def reconstruct(run, x, cats, cache, base, samples, peer):
    from .companion import pool

    contexts, queries, prior = {}, {}, {}
    for j in cats:
        if j not in samples:
            continue
        key = x.columns[j]
        p = pool(samples[j], peer[j], "geometric")
        prior[key] = p / p.sum(1, keepdims=True)
    uncertainty = {c: (1 - p.max(1)).mean() for c, p in prior.items()}
    threshold = sorted(uncertainty.values(), reverse=True)[4] if len(prior) > 4 else -1.0
    for c in prior:
        if uncertainty[c] <= threshold:
            continue
        seen = x[c].notna()
        z = x.drop(columns=c)
        contexts[c] = z[seen], x.loc[seen, c]
        queries[c] = z[~seen]
    estimates = batch(run, contexts, queries, cache)
    results = {k: base.copy() for k in ("original", "light", "quarter", "half")}
    for c, q in estimates.items():
        seen = x[c].notna()
        labels = np.unique(x.loc[seen, c])
        for k, p in mix(prior[c], q).items():
            if k != "original":
                results[k][~seen.to_numpy(), x.columns.get_loc(c)] = labels[p.argmax(1)]
    return results, dict(heads=len(contexts))


def downstream(run, x, q, y, metric):
    from .record_match import baseline

    p = baseline(run, x, q, y, metric)
    aux = batch(run, {"response": (x, y)}, {"response": q}, run.cache)["response"]
    return mix(p, aux), dict(affected=len(q))


def request_heads(x, cats, jobs, queries, grid):
    """Add at most two targets with high class impurity and well observed queries."""
    candidates = {}
    for j in cats:
        col = x.columns[j]
        if col not in jobs[0]:
            continue
        train, labels = jobs[0][col]
        query = queries[0][col]
        use = query.notna().mean(axis=1).to_numpy() >= 0.75
        if use.sum() < 8 or use.mean() < 0.25:
            continue
        prior = labels.value_counts(normalize=True).to_numpy()
        candidates[j] = ((1 - prior @ prior) * use.mean(), use)
    floor = sorted((v[0] for v in candidates.values()), reverse=True)[2] if len(candidates) > 2 else -1
    info = {}
    for j, (value, use) in candidates.items():
        if value <= floor:
            continue
        col = x.columns[j]
        key = f"latent_{j}"
        train, labels = jobs[0][col]
        z, spec = transform(train, labels)
        jobs[1][key] = train, z
        queries[1][key] = dict(X=queries[0][col].iloc[use], output_type="quantiles", quantiles=grid)
        info[j] = key, use, spec
    return info


def apply_heads(x, output, samples, peer, heads):
    from .companion import pool

    for j, (rows, q) in heads.items():
        levels = np.unique(x.iloc[:, j].dropna())
        p = pool(samples[j][rows], peer[j][rows], "geometric")
        p /= p.sum(1, keepdims=True)
        idx = np.flatnonzero(x.iloc[:, j].isna())[rows]
        output[idx, j] = levels[(0.9 * p + 0.1 * q).argmax(1)]
    return dict(heads=len(heads), queries=sum(len(q) for _, q in heads.values()))
