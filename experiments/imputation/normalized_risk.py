"""Approximate expected normalized RMSE using conditional outcomes and observed scale."""

import numpy as np


def shifts(obs, outcomes, probabilities, base):
    """One reweighted step. Freeze the contribution of other hidden cells at its expectation."""
    if not len(obs) or len(base) != len(probabilities) or np.any(probabilities < 0):
        raise ValueError("Invalid conditional distribution")
    p = probabilities / probabilities.sum(axis=1, keepdims=True)
    errors = (outcomes - base[:, None]) ** 2
    marginal = (outcomes - obs.mean()) ** 2
    observed = ((obs - obs.mean()) ** 2).sum()
    variance = (p * marginal).sum(1)
    residual = (p * errors).sum(1)
    floor = max(observed * 1.0e-9, np.finfo(float).tiny)
    scale = observed + variance.sum() - variance[:, None] + marginal
    risk = residual.sum() - residual[:, None] + errors
    # Regularize near-deterministic distributions with one observed variance.
    inv_scale = 1 / np.sqrt(np.maximum(scale, floor))
    inv_risk = 1 / np.sqrt(np.maximum(risk + observed / len(obs), floor))
    mean = (p * outcomes).sum(1)

    def delta(w):
        weight = p * w
        return (weight * outcomes).sum(1) / weight.sum(1) - mean

    return dict(scale=delta(inv_scale), root=delta(inv_risk), joint=delta(inv_scale * inv_risk))


def correct(x, cats, baseline, samples, peer):
    from .companion import pool

    result = {k: baseline.copy() for k in ("original", "scale", "root", "joint", "strong")}
    changed = 0
    for j, a in samples.items():
        if j in cats:
            continue
        z = x.iloc[:, j].to_numpy(float)
        rows = np.isnan(z)
        obs = z[~rows]
        levels = np.unique(obs)
        if len(levels) < 2:
            continue
        if len(levels) <= 10:
            prob = pool(a, peer[j], "geometric")
            outcomes = levels[None, :]
        else:
            outcomes = a.clip(obs.min(), obs.max())
            prob = np.ones_like(a)
        base = baseline[rows, j]
        adjustments = shifts(obs, outcomes, prob, base)
        for k, d in adjustments.items():
            result[k][rows, j] = (base + d).clip(obs.min(), obs.max())
        delta = adjustments["joint"]
        result["strong"][rows, j] = (base + 2 * delta).clip(obs.min(), obs.max())
        changed += int((abs(delta) > 0.01 * obs.std()).sum())
    return result, dict(moved=changed)
