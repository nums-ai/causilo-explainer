"""Estimate which unoccupied levels belong to an incompletely observed interval."""

import numpy as np


def margins(groups, counts, n):
    from scipy.special import gammaln

    g, k = counts.shape
    if k > 64 or g > 512:
        return None
    observed = counts.sum(1)
    hidden = np.bincount(groups[groups >= 0], minlength=g)
    if (observed + hidden).sum() > n:
        return None
    lost = np.clip(1 - (observed + hidden).sum() / n, 0.001, 0.999)
    good = (counts.max(1) <= 1) & (observed + hidden <= k)
    if not good.any():
        return None
    result = np.zeros(counts.shape)
    counts, observed, hidden = counts[good], observed[good], hidden[good]
    g = len(counts)
    left, right = np.triu_indices(k)
    inside = (np.arange(k) >= left[:, None]) & (np.arange(k) <= right[:, None])
    possible = (counts @ inside.T) == observed[:, None]
    spare = right - left + 1 - observed[:, None]
    rest = spare - hidden[:, None]
    valid = possible & (rest >= 0)
    # Rows missing their group key can be anywhere among the spare levels.
    a, b = spare[valid], rest[valid]
    likelihood = np.zeros(valid.shape)
    likelihood[valid] = np.exp(gammaln(a + 1) - gammaln(b + 1) + b * np.log(lost))
    prior = np.ones(len(left)) / len(left)
    for _ in range(16):
        post = likelihood * prior
        post /= post.sum(1, keepdims=True)
        prior = (post.sum(0) + 2 / len(left)) / (g + 2)
    result[good] = ((post * hidden[:, None] / spare.clip(min=1)) @ inside) * (counts == 0)
    return result


def balance(p, expected):
    """Fit row and level totals, allowing a soft deviation from the interval model."""
    if expected.shape != (p.shape[1],) or not np.isclose(expected.sum(), len(p)):
        raise ValueError("Incompatible interval mass")
    mat = p.astype(float) + 0.0005
    for _ in range(24):
        mat /= mat.sum(1, keepdims=True)
        mat *= expected / mat.sum(0).clip(min=1e-10)
    return mat / mat.sum(1, keepdims=True)


def refine(base, partitions, samples, x):
    from .support import posterior

    out = {name: base.copy() for name in ("control", "half", "full")}
    adjusted = 0
    for j, (levels, groups, counts) in partitions.items():
        total = margins(groups, counts, len(x))
        if total is None:
            continue
        p = posterior(samples[j], levels, None, None)
        rows = np.flatnonzero(x.iloc[:, j].isna())
        for key in np.unique(groups[groups >= 0]):
            if not total[key].any():
                continue
            sel = groups == key
            ids = rows[sel]
            values = balance(p[sel], total[key]) @ levels
            out["full"][ids, j] = values
            out["half"][ids, j] = (values + base[ids, j]) / 2
            adjusted += len(ids)
    return out, adjusted
