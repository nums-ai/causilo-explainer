"""Bounded predictive spread weighting on the common observed support."""

import time

import numpy as np
import pandas as pd


def combine(a, b, u, v, spread=None):
    # Positive weights on both branches, even when one posterior collapses.
    w = np.clip((u + 0.01) / (u + 1.5 * v + 0.025), 0.1, 0.8)
    if spread is not None:
        distance = (a - b) / max(1e-10, spread)
        w = w / (1 + (distance / 0.6) ** 2)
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


def estimate(run, x, cats, cache):
    from causilo import CausiloClassifier, CausiloRegressor

    from .companion import impute

    scales = {}
    peer = impute(run, x, cats, scales=scales)
    table = x.to_numpy(float)
    result = {k: table.copy() for k in ["primary", "secondary", "precise", "diffuse"]}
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
        if kind not in cache:
            cache[kind] = cls(**opts)
        model = cache[kind]
        start = time.perf_counter()
        model.fit_batched(contexts)
        run.fit += time.perf_counter() - start
        if kind == "classification":
            for c, values in model.predict_proba_batched(queries).items():
                j, hidden, levels = info[c]
                probs = values[:, np.argsort(model.classes_batched_[c])]
                for k, p in categorical(probs, peer[j]).items():
                    result[k][hidden, j] = levels[p.argmax(1)] if j in cats else p @ levels
        else:
            for c, values in model.predict_batched(queries).items():
                j, hidden, levels = info[c]
                vals = np.clip(values, levels.min(), levels.max())
                spread = np.std(table[~hidden, j])
                width = (vals[:, 95] - vals[:, 31]) / spread
                for k, p in combine(vals.mean(1), peer[j], width, scales[j] / spread, spread).items():
                    result[k][hidden, j] = p
    return result
