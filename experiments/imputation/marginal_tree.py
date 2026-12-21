"""Marginalize absent inputs on a class-conditional tree of observed dependencies."""

import numpy as np
import pandas as pd

BLEND = {"original": 0.0, "light": 0.08, "quarter": 0.25, "half": 0.5}


def encode(x, q):
    """Fit all bins on the observed context. Unseen categories carry no evidence."""
    blocks = []
    for c in x:
        obs = x[c].dropna()
        if obs.nunique() < 2:
            continue
        if pd.api.types.is_numeric_dtype(obs) and obs.nunique() > 10:
            edges = np.unique(np.quantile(obs.to_numpy(float), np.arange(1, 8) / 8))
            v = np.r_[x[c].to_numpy(float), q[c].to_numpy(float)]
            codes = np.where(np.isfinite(v), np.searchsorted(edges, v), -1)
            size = len(edges) + 1
        else:
            levels = pd.Index(obs.unique())
            if len(levels) > 16:
                continue
            codes = np.r_[levels.get_indexer(x[c]), levels.get_indexer(q[c])]
            size = len(levels)
        blocks.append((codes[: len(x)], codes[len(x) :], size))
    return blocks


def tree(blocks):
    # Maximum-weight spanning tree. Correct the leading independence bias
    # and discount pairs with few jointly observed examples.
    d = len(blocks)
    weight = np.zeros((d, d))
    for i, (a, _, m) in enumerate(blocks):
        for j, (b, _, n) in enumerate(blocks[:i]):
            use = (a >= 0) & (b >= 0)
            ab = np.bincount(a[use] * n + b[use], minlength=m * n).reshape(m, n)
            expected = ab.sum(1)[:, None] * ab.sum(0) / max(1, ab.sum())
            ok = ab > 0
            mi = (ab[ok] * np.log(ab[ok] / expected[ok])).sum() - 0.5 * (m - 1) * (n - 1)
            weight[i, j] = weight[j, i] = max(0.0, mi)
    root = int(weight.sum(1).argmax())
    visited = [root]
    edges = []
    while len(visited) < d:
        score = weight[visited].copy()
        score[:, visited] = -1
        row, child = np.unravel_index(score.argmax(), score.shape)
        edges.append((visited[row], child))
        visited.append(child)
    return root, edges


def infer(blocks, labels, prior):
    """Exact sum-product on the discrete tree. Pool rare transitions across classes."""
    k = len(prior)
    root, edges = tree(blocks)
    messages = []
    marginal = []
    for a, b, m in blocks:
        valid = a >= 0
        counts = np.bincount(labels[valid] * m + a[valid], minlength=k * m).reshape(k, m)
        pooled = (counts.sum(0) + 1) / (counts.sum() + m)
        marginal.append((counts + 10 * pooled) / (counts.sum(1, keepdims=True) + 10))
        messages.append(((b[:, None] < 0) | (b[:, None] == np.arange(m)))[:, None, :].astype(float))
    for parent, child in reversed(edges):
        a, _, m = blocks[parent]
        b, _, n = blocks[child]
        seen = (a >= 0) & (b >= 0)
        idx = (labels[seen] * m + a[seen]) * n + b[seen]
        counts = np.bincount(idx, minlength=k * m * n).reshape(k, m, n)
        shared = counts.sum(0) + 0.5
        shared /= shared.sum(1, keepdims=True)
        pseudo = 8 * shared + 4 * marginal[child][:, None, :]
        transition = (counts + pseudo) / (counts.sum(2, keepdims=True) + 12)
        update = np.einsum("qkc,kpc->qkp", messages[child], transition)
        messages[parent] = messages[parent] * update
        messages[child] = None
    likelihood = (messages[root] * marginal[root]).sum(2)
    joint = likelihood * prior
    return joint / joint.sum(1, keepdims=True)


def forecast(x, q, y):
    if not x.columns.equals(q.columns) or not x.index.equals(y.index) or y.isna().any():
        raise ValueError("Misaligned or missing training responses")
    _, labels, counts = np.unique(y, return_inverse=True, return_counts=True)
    if max(len(x), len(q)) > 8192 or x.shape[1] > 64 or len(counts) > 32:
        return None
    blocks = encode(x, q)
    if not blocks:
        return None
    return infer(blocks, labels, counts / len(y))


def reconstruct(x, cats, base, samples, peer):
    from .companion import pool

    out = {k: base.copy() for k in BLEND}
    heads = 0
    for j in cats:
        if j not in samples or j not in peer:
            continue
        c = x.columns[j]
        observed = x[c].notna()
        y = x.loc[observed, c]
        if y.nunique() < 2:
            continue
        a = x.drop(columns=c)
        pred = forecast(a.loc[observed], a.loc[~observed], y)
        if pred is None:
            continue
        heads += 1
        p = pool(samples[j], peer[j], "geometric")
        p /= p.sum(1, keepdims=True)
        for name, w in BLEND.items():
            if w:
                out[name][~observed.to_numpy(), j] = np.unique(y)[((1 - w) * p + w * pred).argmax(1)]
    return out, dict(tree_heads=heads)


def downstream(run, x, q, y, metric):
    from .record_match import baseline

    p = baseline(run, x, q, y, metric)
    aux = forecast(x, q, y)
    if aux is None:
        raise ValueError("Outside classification pilot")
    return {k: p + w * (aux - p) for k, w in BLEND.items()}, dict(affected=len(q))
