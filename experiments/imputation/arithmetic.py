"""Select compact numerical expressions by replicated training signal."""

import numpy as np


def expressions(z, i, j):
    a, b = z[:, i], z[:, j]
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        return np.stack([a + b, a - b, a * b, a / b, b / a], axis=-1)


def signal(z, y):
    # Squared projection onto each standardized input. For one-hot responses
    # sum explained class variances, normalized by the total label variance.
    finite = np.isfinite(z)
    good = finite.sum(axis=0) >= max(48, len(z) // 5)
    z = np.where(finite, z, 0.0)
    mean = z.sum(axis=0) / finite.sum(axis=0).clip(min=1)
    z = np.where(finite, z - mean, 0.0)
    y = y - y.mean(axis=0)
    covariance = z.T @ y
    strength = (covariance**2).sum(axis=1) / ((z * z).sum(axis=0) * (y * y).sum()).clip(min=1e-15)
    return strength * good


def transform(train, query, labels, classification):
    if not train.columns.equals(query.columns) or not train.index.equals(labels.index):
        raise ValueError("Misaligned context")
    cols = train.select_dtypes("number").columns
    if not 2 <= len(cols) <= 24 or not 192 <= len(train) <= 8192:
        return train, query
    x = train[cols].to_numpy(float)
    if classification:
        levels, codes = np.unique(labels, return_inverse=True)
        if len(levels) > 32:
            return train, query
        y = np.eye(len(levels))[codes]
    else:
        y = labels.to_numpy(float)[:, None]
    i, j = np.triu_indices(len(cols), 1)
    sample = np.random.default_rng(438).permutation(len(train))[:1024]
    scores = []
    for ids in np.array_split(sample, 2):
        raw = x[ids]
        singles = signal(raw, y[ids])
        pair = expressions(raw, i, j).reshape(len(ids), -1)
        scores.append(signal(pair, y[ids]).reshape(-1, 5) - np.maximum(singles[i], singles[j])[:, None])
    replicated = np.minimum(*scores)
    options = np.flatnonzero(replicated.max(axis=1) > 0.025)
    if not len(options):
        return train, query
    chosen = options[np.argsort(-replicated.max(axis=1)[options])[:2]]
    kinds = replicated[chosen].argmax(axis=1)

    def apply(frame):
        out = frame.copy()
        values = expressions(frame[cols].to_numpy(float), i[chosen], j[chosen])[
            :, np.arange(len(chosen)), kinds
        ]
        for k, v in enumerate(values.T):
            name = f"__arithmetic_{k}"
            if name in out:
                raise ValueError("Reserved column")
            out[name] = np.where(np.isfinite(v), v, np.nan)
        return out

    return apply(train), apply(query)
