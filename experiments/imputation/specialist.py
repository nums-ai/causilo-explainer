"""Condition on the most common new missing-feature pattern in a query batch."""

import time

import numpy as np

from .adapter import Downstream
from .gate import route
from .rq2 import aligned_probabilities, loss_metrics


def signature(train_mask, query_mask):
    if route(train_mask, query_mask) == "native":
        return None
    masks, counts = np.unique(query_mask.to_numpy(), axis=0, return_counts=True)
    for i in np.argsort(-counts):
        pattern = masks[i]
        if counts[i] < 0.15 * len(query_mask):
            break
        if not pattern.any() or pattern.all():
            continue
        base = np.mean(np.all(train_mask.to_numpy()[:, pattern], axis=1))
        if counts[i] / len(query_mask) - base >= 0.10:
            return pattern
    return None


def predict(run, x, q, y, metric, *, members=1, adapt=True, seed=42):
    pattern = signature(x.isna(), q.isna()) if adapt else None
    subset = (
        np.zeros(len(q), bool) if pattern is None else q.iloc[:, pattern].isna().all(axis=1).to_numpy()
    )
    reg = metric == "rmse"
    out = np.empty(len(q) if reg else (len(q), y.nunique()))
    for active in (False, True):
        rows = active == subset
        if not rows.any():
            continue
        cols = x.columns[~pattern] if active else x.columns
        start = time.perf_counter()
        backend = run.backend("regression" if reg else "classification", seed)
        backend.model_options["n_estimators"] = members
        model = Downstream(backend, run.cache).fit(x.loc[:, cols], y)
        run.fit += time.perf_counter() - start
        test = q.loc[rows, cols]
        out[rows] = (
            model(test).to_numpy() if reg else aligned_probabilities(model.predict_proba(test), y)
        )
    if not reg:
        out /= out.sum(axis=1, keepdims=True)
    return out, int(subset.sum())


def evaluate_specialist(run, x, q, y, v, metric, *, members=1, adapt=True, seed=42):
    p, count = predict(run, x, q, y, metric, members=members, adapt=adapt, seed=seed)
    return dict(specialized_rows=count, **loss_metrics(p, v, y, metric))
