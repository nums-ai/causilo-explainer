"""Disjoint train-mask interventions for two predictors on diffuse excess gaps."""

import numpy as np

from .batch_policy import resample
from .companion import supervised, thin_context
from .consensus import combine
from .cover_down import importance, plan
from .overlap import batched
from .record_match import lookup
from .tilt import reorder


def alternate(x, missing, strength):
    """The peer corrupts group zero. Perturb only one of the other two groups."""
    if not x.columns.equals(missing.columns) or any(t != np.dtype(bool) for t in missing.dtypes):
        raise ValueError("Expected aligned masks")
    rows = np.random.default_rng(86).permutation(len(x)) % 3 == 1
    train = x.iloc[rows]
    subset = resample(train, missing.to_numpy(), 617, True)
    flags = np.zeros(x.shape, bool)
    flags[rows] = reorder(train, subset, strength).isna().to_numpy()
    return x.mask(flags)


def forecast(run, x, q, y, metric):
    missing = q.isna()
    train, strength = thin_context(x, missing)
    peer = supervised(run, train, q, y, metric)
    all_rows = np.ones(len(q), bool)
    jobs = [(x.columns, all_rows, x, y), (x.columns, all_rows, alternate(x, missing, strength), y)]
    groups = plan(x.isna(), missing, importance(x, y, metric), limit=1)
    if groups:
        cols, rows = groups[0]
        kept = x.columns.delete(cols)
        jobs.append((kept, rows, thin_context(x[kept], missing.loc[rows, kept])[0], y))
    base, second, *projected = batched(run, jobs, q, metric)
    donor, confidence, count = lookup(x, q, y, metric)

    def mix(a, b, w):
        if metric == "rmse":
            return a + w * (b - a)
        return combine(a, b, np.unique(y, return_counts=True)[1], w)["logpool"]

    def finish(a, w):
        p = mix(a, peer, w)
        if projected:
            p[rows] = 0.5 * (p[rows] + mix(projected[0], peer[rows], w))
        if count and confidence > 0.8:
            p += np.clip((confidence - 0.8) * 4, 0, 0.8) * np.nan_to_num(donor - p)
        return p

    old = finish(base, 0.75)
    new = finish(second, 0.75)
    return dict(
        original=old, complement=new, balanced=finish(second, 0.5), blend=0.5 * (old + new)
    ), dict(affected=len(q), strength=strength)
