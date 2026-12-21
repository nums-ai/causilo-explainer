"""Estimate conditional means by inverting transformed quantiles before averaging."""

import time

import numpy as np
import pandas as pd


def scales(y):
    from statistics import NormalDist

    if not np.isfinite(y).all() or y.nunique() < 2:
        raise ValueError("Expected finite varying responses")
    values = y.to_numpy(float)
    low, high = values.min(), values.max()
    center = np.median(values)
    scale = max(np.median(np.abs(values - center)), 0.05 * values.std())
    z = np.arcsinh((values - center) / scale)
    ranks = np.vectorize(NormalDist().inv_cdf)((y.rank().to_numpy() - 0.5) / len(values))
    grid, index = np.unique(ranks, return_index=True)
    return {
        "raw": (y, lambda samples: np.clip(samples, low, high)),
        "tail": (
            pd.Series(z, index=y.index),
            lambda samples: center + scale * np.sinh(np.clip(samples, z.min(), z.max())),
        ),
        "rank": (
            pd.Series(ranks, index=y.index),
            lambda samples: np.interp(samples, grid, values[index]),
        ),
    }


def forecast(run, x, q, y, metric):
    from .adapter import Downstream
    from .companion import thin_context
    from .record_match import baseline
    from .shortcut import route

    if metric != "rmse" or not x.index.equals(y.index) or max(len(x), len(q)) > 8192 or x.shape[1] > 64:
        raise ValueError("Regression pilot only")
    p = baseline(run, x, q, y, metric)
    action, drop = route(x.isna(), q.isna())
    rows = np.ones(len(q), bool)
    if action == "project":
        rows = q.iloc[:, drop].isna().all(axis=1).to_numpy()
        x, q = x.iloc[:, ~drop], q.iloc[rows, ~drop]
    elif action == "half":
        x = thin_context(x, q.isna())[0]
    arms = scales(y)
    model = Downstream(run.backend("regression", 137), run.cache.setdefault("responses", {})).model
    grid = ((np.arange(127) + 0.5) / 127).tolist()
    start = time.perf_counter()
    model.fit_batched({k: (x, label) for k, (label, _) in arms.items()})
    run.fit += time.perf_counter() - start
    values = model.predict_batched({k: dict(X=q, output_type="quantiles", quantiles=grid) for k in arms})
    out = dict(original=p)
    for k, (_, decode) in arms.items():
        mean = decode(np.asarray(values[k], float)).mean(1)
        for name, w in (("light", 0.2), ("half", 0.5)):
            pred = p.copy()
            pred[rows] += w * (mean - pred[rows])
            out[k + "_" + name] = pred
    return out, dict(affected=int(rows.sum()), contexts=len(arms))
