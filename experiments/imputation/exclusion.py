"""Estimate class exclusions on supported training subgroups."""

from itertools import combinations

import numpy as np
import pandas as pd


def factor(train, query):
    seen = train.dropna()
    if seen.nunique() < 2:
        return None
    if pd.api.types.is_numeric_dtype(seen) and seen.nunique() > 12:
        cuts = np.unique(np.quantile(seen, np.arange(1, 8) / 8))

        def encode(x):
            return np.where(x.isna(), -1, np.searchsorted(cuts, x.to_numpy(float)))

        return encode(train), encode(query), len(cuts) + 1
    levels = pd.Index(seen.unique())
    if len(levels) > 24:
        return None
    return levels.get_indexer(train), levels.get_indexer(query), len(levels)


def evidence(train, query, labels):
    """Require class absences where its training prevalence predicts many occurrences."""
    if not train.columns.equals(query.columns) or len(train) != len(labels):
        raise ValueError("Misaligned training data")
    levels, y, count = np.unique(labels, return_inverse=True, return_counts=True)
    k = len(levels)
    out = np.zeros((len(query), k))
    if not 2 <= k <= 32 or len(train) < 150 or max(len(train), len(query)) > 8192 or train.shape[1] > 64:
        return out
    prior = count / len(y)

    def histogram(key, width):
        good = key >= 0
        return np.bincount(key[good] * k + y[good], minlength=width * k).reshape(width, k)

    features = []
    for c in train:
        values = factor(train[c], query[c])
        if values is None:
            continue
        a, b, width = values
        hist = histogram(a, width)
        n = hist.sum(1, keepdims=True)
        score = ((hist - n * prior) ** 2 / (n + 10)).sum() - width * (1 - prior @ prior)
        features.append((score, a, b, width))
    features.sort(key=lambda v: -v[0])
    features = features[:8]
    for size in range(1, 4):
        for group in combinations(features, size):
            u = np.zeros(len(train), int)
            v = np.zeros(len(query), int)
            width = 1
            for _, a, b, w in group:
                u = np.where((u < 0) | (a < 0), -1, w * u + a)
                v = np.where((v < 0) | (b < 0), -1, w * v + b)
                width *= w
            if width > 1024:
                continue
            hist = histogram(u, width)
            n = hist.sum(1, keepdims=True)
            # Negative log probability of no examples under equal prevalence.
            surprise = -n * np.log1p(-prior)
            penalty = np.where((hist == 0) & (n >= 16), np.clip((surprise - 6) / 10, 0, 1), 0.0)
            ok = v >= 0
            out[ok] = np.maximum(out[ok], penalty[v[ok]])
    # Conflicting rules can rule out every class. Abstain on such rows.
    out[(out > 0).all(1)] = 0
    return out


def adjust(p, signal, strength):
    q = p * np.exp(-strength * signal)
    return q / q.sum(1, keepdims=True)


def downstream(run, x, q, y, metric):
    from .record_match import forecast, lookup
    from .shortcut import route
    from .specialist_pool import block_peer, estimate

    signal = evidence(x, q, y)
    _, confidence, count = lookup(x, q, y, metric)
    if count and confidence > 0.8:
        p = forecast(run, x, q, y, metric)[0]["strict"]
    elif route(x.isna(), q.isna())[0] == "project":
        p = block_peer(run, x, q, y, metric)[0]["light"]
    else:
        p = estimate(run, x, q, y, metric)[0]["half"]
    return {
        k: adjust(p, signal, w)
        for k, w in [("original", 0), ("light", 0.3), ("half", 0.7), ("strong", 1.5)]
    }, dict(affected=int(signal.any(1).sum()))
