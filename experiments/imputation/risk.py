"""Limit the increase in log loss for every possible label on familiar masks."""

import numpy as np


def protect(base, candidate, epsilon=0.009):
    """Redistribute only probability remaining above the class-wise lower bounds."""
    if not np.isfinite(epsilon) or epsilon < 0 or base.shape != candidate.shape or base.ndim != 2:
        raise ValueError("Invalid bound or shape")
    for p in (base, candidate):
        if not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(1), 1, rtol=0, atol=1e-8):
            raise ValueError("Invalid probabilities")
    base = base.astype(float) / base.astype(float).sum(1, keepdims=True)
    lower = base ** (1 + epsilon)
    available = np.maximum(0, 1 - lower.sum(1, keepdims=True))
    surplus = (candidate - lower).clip(min=0)
    denom = surplus.sum(1, keepdims=True)
    return lower + available * np.divide(surplus, denom, out=base.copy(), where=denom > 0)


def evaluate(run, x, q, y, metric):
    from .companion import dual
    from .consensus import combine
    from .prior_batch import calibrate
    from .sparse_guard import skip

    preds, info = dual(run, x, q, y, metric, thin=True)
    if metric == "rmse" or not info["active"]:
        raise ValueError("Classification companion required")
    base = preds["base"]
    pool = combine(
        base,
        preds["peer"],
        np.unique(y, return_counts=True)[1],
        0.75 if info["action"] == "half" else 0.5,
    )["logpool"]
    batch = calibrate(pool, y.to_numpy(), False)[0]
    train = x.isna()
    query = q.isna()
    sparse = skip(train, query)
    familiar = np.maximum(query.mean().to_numpy() - train.mean().to_numpy(), 0).mean() < 0.05
    capped = protect(base, pool)
    return dict(
        base=base,
        original=preds["asymmetric"],
        logpool=pool,
        batch=batch,
        sparse=capped if sparse else pool,
        familiar=capped if familiar else pool,
        capped=capped,
    ), dict(**info, narrow=bool(sparse), stable=bool(familiar))
