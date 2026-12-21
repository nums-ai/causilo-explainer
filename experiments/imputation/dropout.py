"""Batch sensitivity under stable feature marginals and rank-dependent selection."""

import numpy as np
import pandas as pd


def propensities(train, query):
    """Pool the numeric rank shift. Unordered levels have separate density ratios."""
    if not train.columns.equals(query.columns) or len(query) < 1:
        raise ValueError("Unaligned batch")
    p = np.zeros(train.shape)
    deviation = np.zeros_like(p)
    numerator = 0.0
    information = 0.0
    for j, c in enumerate(train):
        valid = train[c].notna().to_numpy()
        a = train[c].dropna()
        b = query[c].dropna()
        if len(a) < 40 or len(b) < 20:
            continue
        missing = float(np.clip(1 - (len(b) / len(query)) / (len(a) / len(train)), 0, 1))
        p[valid, j] = missing
        if not 0.05 < missing < 0.85:
            continue
        if pd.api.types.is_numeric_dtype(a):
            ref = np.sort(a.to_numpy(float))

            def rank(z):
                return (np.searchsorted(ref, z, "left") + np.searchsorted(ref, z, "right")) / len(
                    ref
                ) - 1

            u = rank(a.to_numpy(float))
            var = np.mean(u * u)
            if var < 0.01:
                continue
            factor = missing / (1 - missing)
            effective = len(a) * len(b) / (len(a) + len(b))
            numerator -= effective * factor * rank(b.to_numpy(float)).mean()
            information += effective * factor**2 * var
            deviation[valid, j] = missing * u
        else:
            counts = a.value_counts()
            seen = b.value_counts().reindex(counts.index, fill_value=0)
            expected = counts * len(b) / len(a)
            reduction = (1 - missing) * (expected - seen) / (expected + 16)
            delta = reduction.to_numpy()[counts.index.get_indexer(a)]
            deviation[valid, j] = delta - delta.mean()
    # Uninformative batches revert to random removal. Numeric and nominal
    # summaries need no column ordering and have no access to outcomes.
    slope = (
        float(np.clip(numerator / (information + 12), -1, 1))
        if abs(numerator) > 2.5 * np.sqrt(information)
        else 0.0
    )
    for j, c in enumerate(train):
        if pd.api.types.is_numeric_dtype(train[c]):
            deviation[:, j] *= slope
        elif not slope:
            deviation[:, j] = 0
    return p, (p + deviation).clip(0, 1), slope


def views(x, q):
    flat, biased, slope = propensities(x, q)
    rng = np.random.default_rng(732)
    selected = rng.permutation(len(x)) % 3 != 0
    masks = [np.zeros_like(flat, dtype=bool) for _ in range(2)]
    for j in range(x.shape[1]):
        ids = np.flatnonzero(selected & (flat[:, j] > 0))
        count = int(round(flat[ids, j].sum()))
        if not count:
            continue
        # Coupled draws. In each view adjust marginal probabilities to sum
        # to the same integer, then sample systematically in random order.
        ids = rng.permutation(ids)
        ticks = np.arange(count) + rng.random()
        for mask, rates in zip(masks, [flat, biased], strict=True):
            v = rates[ids, j]
            if v.sum() > count:
                v = v * (count / v.sum())
            else:
                v = v + (1 - v) * ((count - v.sum()) / (len(v) - v.sum())) if v.sum() < count else v
            where = np.searchsorted(v.cumsum(), ticks, side="right")
            mask[ids[where], j] = True
    if not np.array_equal(masks[0].sum(0), masks[1].sum(0)):
        raise ValueError("Unmatched counts")
    return x.mask(masks[0]), x.mask(masks[1]), slope


def forecast(run, x, q, y, metric):
    from .companion import supervised
    from .consensus import combine
    from .specialist import predict

    a, b, slope = views(x, q)
    base = predict(run, x, q, y, metric, adapt=False)[0]
    random = supervised(run, a, q, y, metric)
    targeted = supervised(run, b, q, y, metric) if slope else random

    def pool(other):
        if metric == "rmse":
            return 0.25 * base + 0.75 * other
        return combine(base, other, np.unique(y, return_counts=True)[1], 0.75)["logpool"]

    return dict(base=base, random=pool(random), biased=pool(targeted), peer=targeted), dict(slope=slope)
