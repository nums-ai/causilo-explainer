"""Bounded predictive spread weighting on the common observed support."""

import time

import numpy as np
import pandas as pd


def weight(a, b, u, v, spread):
    # Positive weights on both branches, even when one posterior collapses.
    w = np.clip((u + 0.01) / (u + 1.5 * v + 0.025), 0.1, 0.8)
    if spread is not None:
        distance = (a - b) / max(1e-10, spread)
        w = w / (1 + (distance / 0.6) ** 2)
    return w


def precise_mean(a, b, u, v, spread):
    return a + weight(a, b, u, v, spread) * (b - a)


def combine(a, b, u, v, spread=None):
    w = weight(a, b, u, v, spread)
    return {
        "primary": a,
        "secondary": b,
        "precise": a + w * (b - a),
        "diffuse": a + (0.85 - w) * (b - a),
    }


def categorical(a, b):
    def impurity(p):
        return np.maximum(0.0, 1 - (p * p).sum(1, keepdims=True))

    return combine(a, b, impurity(a), impurity(b))


def estimate(run, x, cats, cache, *, transport=False):
    from causilo import CausiloClassifier, CausiloRegressor

    from .companion import impute

    scales = {}
    peer = {} if transport else impute(run, x, cats, scales=scales)
    table = x.to_numpy(float)
    arms = (
        ["raw", "soft", "balanced", "contrast"]
        if transport
        else ["primary", "secondary", "precise", "diffuse"]
    )
    result = {k: table.copy() for k in arms}
    grid = ((np.arange(127) + 0.5) / 127).tolist()
    for kind, cls in [("classification", CausiloClassifier), ("regression", CausiloRegressor)]:
        contexts, queries, info = {}, {}, {}
        for j, c in enumerate(x):
            hidden = x[c].isna().to_numpy()
            if not hidden.any():
                continue
            values = table[~hidden, j]
            levels, codes = np.unique(values, return_inverse=True)
            discrete = j in cats or len(levels) <= 10
            if discrete != (kind == "classification"):
                continue
            if len(levels) == 1:
                for out in result.values():
                    out[hidden, j] = levels[0]
                continue
            z = x.drop(columns=c)
            a, b = z.loc[~hidden], z.loc[hidden]
            contexts[c] = (a, pd.Series(codes if discrete else values, index=a.index))
            queries[c] = b if discrete else dict(X=b, output_type="quantiles", quantiles=grid)
            info[c] = (j, hidden, levels)
        if not contexts:
            continue
        opts = run.backend(kind).model_options
        if transport:
            opts["n_estimators"] = 3
        if (kind, transport) not in cache:
            cache[kind, transport] = cls(**opts)
        model = cache[kind, transport]
        start = time.perf_counter()
        model.fit_batched(contexts)
        run.fit += time.perf_counter() - start
        if kind == "classification":
            for c, values in model.predict_proba_batched(queries).items():
                j, hidden, levels = info[c]
                probs = values[:, np.argsort(model.classes_batched_[c])]
                candidates = (
                    balance(probs, table[~hidden, j]) if transport else categorical(probs, peer[j])
                )
                for k, p in candidates.items():
                    result[k][hidden, j] = levels[p.argmax(1)] if j in cats else p @ levels
        else:
            for c, values in model.predict_batched(queries).items():
                j, hidden, levels = info[c]
                vals = np.clip(values, levels.min(), levels.max())
                spread = np.std(table[~hidden, j])
                width = (vals[:, 95] - vals[:, 31]) / spread
                candidates = (
                    redistribute(vals, table[~hidden, j])
                    if transport
                    else combine(vals.mean(1), peer[j], width, scales[j] / spread, spread)
                )
                for k, p in candidates.items():
                    result[k][hidden, j] = p
    return result


def balance(probs, observed):
    """Iteratively adjust class mass for a randomly missing target."""
    counts = np.unique(observed, return_counts=True)[1]
    prior = counts / counts.sum()

    def rake(p):
        q = p.astype(float).clip(min=1e-8)
        for _ in range(8):
            q *= prior / q.mean(axis=0)
            q /= q.sum(axis=1, keepdims=True)
        return q

    calibrated = rake(probs)
    return {
        "raw": probs,
        "soft": (probs + calibrated) * 0.5,
        "balanced": calibrated,
        "contrast": rake(probs**1.35),
    }


def redistribute(samples, observed):
    """Push the pooled conditional quantile grid to the observed marginal, preserving ties."""
    values, idx, counts = np.unique(samples.ravel(), return_inverse=True, return_counts=True)
    ranks = (counts.cumsum() - 0.5 * counts) / samples.size
    target = np.interp(ranks, (np.arange(len(observed)) + 0.5) / len(observed), np.sort(observed))
    adjusted = target[idx].reshape(samples.shape)
    raw = samples.mean(1)
    balanced = adjusted.mean(1)
    # Shift locations only in proportion to the implied between-row signal.
    weight = np.clip(raw.std() / max(np.std(observed), 1e-10), 0, 1)
    return {
        "raw": raw,
        "soft": 0.5 * (raw + balanced),
        "balanced": balanced,
        "contrast": raw + weight * (balanced - raw),
    }
