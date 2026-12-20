"""Train-only mixed-rank conditional residuals as side information for Causilo."""

import numpy as np
import pandas as pd

from .conditional import moments


def coordinates(train, query):
    blocks = []
    for c in train:
        observed = train[c].dropna()
        if len(observed) < 32 or observed.nunique() < 2:
            continue
        both = pd.concat((train[c], query[c]), ignore_index=True)
        if pd.api.types.is_numeric_dtype(observed):
            ref = np.sort(observed.to_numpy(float))
            v = both.to_numpy(float)
            rank = (np.searchsorted(ref, v, "left") + np.searchsorted(ref, v, "right")) / len(ref) - 1
            value = rank[:, None]
        else:
            levels = observed.value_counts().index
            index = levels.get_indexer(both)
            value = (index[:, None] == np.arange(min(4, len(levels) - 1))).astype(float)
        value[both.isna().to_numpy()] = np.nan
        blocks.append(value)
    if not blocks:
        return None
    z = np.hstack(blocks)
    center = np.nanmean(z[: len(train)], axis=0)
    scale = np.maximum(0.1, np.nanstd(z[: len(train)], axis=0))
    return np.clip((z - center) / scale, -5, 5)


def transform(train, query):
    """Append at most six contrasts. No target or query-fitted transformation."""
    n = len(train)
    if train.shape[1] > 48 or n > 16384:
        return train, query
    z = coordinates(train, query)
    if z is None or z.shape[1] < 2:
        return train, query
    corr, _, _, count = moments(z[:n])
    corr *= count / (count + 50)
    # Ridge conditional coefficients, with shrinkage to ensure positive definiteness.
    ridge = max(0.10, -np.linalg.eigvalsh(corr).min() - 0.9)
    precision = np.linalg.inv(corr + (1 + ridge) * np.eye(len(corr)))
    weights = -precision / precision.diagonal()
    np.fill_diagonal(weights, 0)
    predicted = np.nan_to_num(z) @ weights
    error = z - predicted
    gain = 1 - np.nanmean(error[:n] ** 2, axis=0) / np.maximum(np.nanmean(z[:n] ** 2, axis=0), 1e-6)
    best = np.argsort(-gain)[:6]
    a, b = train.copy(), query.copy()
    for i in best:
        if gain[i] < 0.05:
            break
        name = f"__contrast_{i}"
        if name in train:
            raise ValueError("Reserved column")
        v = error[:, i]
        a[name] = v[:n]
        b[name] = v[n:]
    return a, b


def downstream(run, x, q, y, metric):
    from .specialist import predict

    a, b = transform(x, q)
    return predict(run, a, b, y, metric, adapt=False)[0]


def row_loss(p, y, truth, metric):
    if metric == "rmse":
        return (truth.to_numpy() - p) ** 2
    ids = pd.Index(sorted(y.unique())).get_indexer(truth)
    if (ids < 0).any():
        raise ValueError("Unknown class")
    return -np.log(np.maximum(1e-15, p[np.arange(len(ids)), ids]))


def audit(ref, p, y, truth, q, metric):
    """Return aggregate paired losses only. Never expose these to prediction."""
    old = row_loss(ref, y, truth, metric)
    new = row_loss(p, y, truth, metric)
    gaps = q.isna().mean(axis=1).to_numpy()
    groups = np.digitize(gaps, [0, 0.25, 0.5], right=True)
    return {
        str(i): dict(
            rows=int(sel.sum()),
            before=float(old[sel].sum()),
            after=float(new[sel].sum()),
            wins=int((new[sel] < old[sel]).sum()),
        )
        for i in range(4)
        if (sel := groups == i).any()
    }
