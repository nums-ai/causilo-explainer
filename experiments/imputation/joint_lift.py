"""Measure how unusual an observed pair is relative to its training marginals."""

import numpy as np


def transform(x, q):
    from .marginal_tree import encode

    if not x.columns.equals(q.columns):
        raise ValueError("Different columns")
    if x.shape[1] > 64 or len(x) > 100000 or len(q) > 50000:
        return x, q
    blocks = encode(x, q)
    # Rank on a fixed training sample. Remove the leading independence bias.
    rows = np.random.default_rng(81).permutation(len(x))[:2048]
    data = np.array([a[rows] for a, _, _ in blocks])
    pairs = []
    for i, (_, _, m) in enumerate(blocks):
        for j, (_, _, n) in enumerate(blocks[:i]):
            obs = (data[i] >= 0) & (data[j] >= 0)
            total = obs.sum()
            if total < max(96, 4 * m * n):
                continue
            counts = np.bincount(data[i, obs] * n + data[j, obs], minlength=m * n).reshape(m, n)
            expected = np.outer(counts.sum(1), counts.sum(0)) / total
            used = counts > 0
            score = (
                counts[used] @ np.log(counts[used] / expected[used]) - 0.5 * (m - 1) * (n - 1)
            ) / len(rows)
            if score > 0.025:
                pairs.append((score, i, j))
    if not pairs:
        return x, q
    a, b = x.copy(), q.copy()
    for k, (_, i, j) in enumerate(sorted(pairs, reverse=True)[:4]):
        key = f"__lift_{k}"
        if key in a:
            raise ValueError("Reserved lift column")
        u, z, m = blocks[i]
        v, w, n = blocks[j]
        valid = (u >= 0) & (v >= 0)
        counts = np.bincount(u[valid] * n + v[valid], minlength=m * n).reshape(m, n)
        expected = np.outer(counts.sum(1), counts.sum(0)) / counts.sum()
        # Identical score for the same pair in training and query, no labels.
        lift = np.log((counts + 4) / (expected + 4))
        a[key] = np.where(valid, lift[u, v], np.nan)
        b[key] = np.where((z >= 0) & (w >= 0), lift[z, w], np.nan)
    return a, b


def score(run, x, q, y, metric):
    from .specialist import predict

    a, b = transform(x, q)
    base = predict(run, x, q, y, metric, adapt=False)[0]
    direct = predict(run, a, b, y, metric, adapt=False)[0]
    return dict(
        base=base, direct=direct, light=0.75 * base + 0.25 * direct, half=(base + direct) / 2
    ), dict(extra_columns=a.shape[1] - x.shape[1])
