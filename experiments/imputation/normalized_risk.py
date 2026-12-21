"""Approximate expected normalized RMSE using conditional outcomes and observed scale."""

import numpy as np


def shifts(obs, outcomes, probabilities, base, *, capped=False, only64=False):
    """One reweighted step. Freeze the contribution of other hidden cells at its expectation."""
    if not len(obs) or len(base) != len(probabilities) or np.any(probabilities < 0):
        raise ValueError("Invalid conditional distribution")
    p = probabilities / probabilities.sum(axis=1, keepdims=True)
    errors = (outcomes - base[:, None]) ** 2
    observed = ((obs - obs.mean()) ** 2).sum()
    residual = (p * errors).sum(1)
    floor = max(observed * 1.0e-9, np.finfo(float).tiny)
    if not only64:
        risk = residual.sum() - residual[:, None] + errors
        # Regularize near-deterministic distributions with one observed variance.
        inv_risk = 1 / np.sqrt(np.maximum(risk + observed / len(obs), floor))
    mean = (p * outcomes).sum(1)

    def delta(w):
        weight = p * w
        return (weight * outcomes).sum(1) / weight.sum(1) - mean

    if capped or only64:
        # Correlated errors can have far fewer effective observations
        # than there are missing entries. Bound only the other rows.
        out = {} if only64 else {"root": delta(inv_risk), "double": 2 * delta(inv_risk)}
        for cap in (64,) if only64 else (16, 64, 128):
            other = (residual.sum() - residual[:, None]) * min(1.0, cap / max(1, len(base) - 1))
            out[f"cap{cap}"] = delta(
                1 / np.sqrt(np.maximum(other + errors + observed / len(obs), floor))
            )
        return out
    marginal = (outcomes - obs.mean()) ** 2
    variance = (p * marginal).sum(1)
    scale = observed + variance.sum() - variance[:, None] + marginal
    inv_scale = 1 / np.sqrt(np.maximum(scale, floor))
    return dict(scale=delta(inv_scale), root=delta(inv_risk), joint=delta(inv_scale * inv_risk))


def correct(x, cats, baseline, samples, peer, *, capped=False, only64=False):
    from .companion import pool

    capped = capped or only64
    keys = (
        ("cap64",)
        if only64
        else (
            ("original", "root", "double", "cap16", "cap64", "cap128")
            if capped
            else ("original", "scale", "root", "joint", "strong")
        )
    )
    result = {k: baseline.copy() for k in keys}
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
        adjustments = shifts(obs, outcomes, prob, base, capped=capped, only64=only64)
        for k, d in adjustments.items():
            result[k][rows, j] = (base + d).clip(obs.min(), obs.max())
        delta = adjustments["cap64" if capped else "joint"]
        if not capped:
            result["strong"][rows, j] = (base + 2 * delta).clip(obs.min(), obs.max())
        changed += int((abs(delta) > 0.01 * obs.std()).sum())
    return result, dict(moved=changed)
