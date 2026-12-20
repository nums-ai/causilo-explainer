"""Specialize the primary model for one missing subset while retaining a full peer."""

import numpy as np

from .companion import dual, thin_context
from .consensus import combine
from .cover_down import importance, plan
from .specialist import predict


def estimate(run, x, q, y, metric):
    if len(x) > 8192 or x.shape[1] > 64 or len(q) > 8192:
        raise ValueError("Pilot scope")
    preds, info = dual(run, x, q, y, metric, thin=True)
    action = info["action"]
    weight = 0.75 if action == "half" else 0.5

    def mix(p):
        if metric == "rmse":
            return p + weight * (preds["peer"] - p)
        return combine(p, preds["peer"], np.unique(y, return_counts=True)[1], weight)["logpool"]

    base = preds["base"]
    control = mix(base)
    groups = plan(x.isna(), q.isna(), importance(x, y, metric), limit=1)
    projected = base.copy()
    seen = 0
    if groups:
        cols, rows = groups[0]
        kept = x.columns.delete(cols)
        query = q.loc[rows, kept]
        train = x[kept]
        if action == "half":
            train = thin_context(train, query.isna())[0]
        projected[rows] = predict(run, train, query, y, metric, adapt=False)[0]
        seen = int(rows.sum())
    adjusted = mix(projected)
    return dict(
        original=preds["asymmetric"],
        control=control,
        specialized=adjusted,
        half=0.5 * (control + adjusted),
    ), dict(**info, affected=seen)
