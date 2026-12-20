"""Predict from agreement between conditional models without query-label calibration."""

import numpy as np


def combine(a, b, prior, weight):
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != len(prior):
        raise ValueError("Misaligned predictions")
    prior = prior / prior.sum()
    p = (1 - weight) * a + weight * b
    u = np.log(a.clip(min=1e-9) / prior)
    v = np.log(b.clip(min=1e-9) / prior)
    disagreement = 0.5 * np.abs(a - b).sum(1, keepdims=True)
    common = np.where(u * v > 0, np.sign(u) * np.minimum(abs(u), abs(v)), 0)

    def normalize(scores):
        z = np.exp(scores - scores.max(1, keepdims=True))
        return z / z.sum(1, keepdims=True)

    logpool = np.log(prior) + (1 - weight) * u + weight * v
    agreement = np.log(p.clip(min=1e-10)) + 0.10 * common.clip(-2, 2) * (1 - disagreement)
    # Shrink deviations from the training prior specifically on discordant rows.
    reduced = np.log(prior) + (1 - 0.5 * disagreement) * np.log(p.clip(min=1e-10) / prior)
    return dict(
        logpool=normalize(logpool),
        shared=normalize(agreement),
        cautious=normalize(reduced),
        softer=normalize(np.log(p.clip(min=1e-10)) * 0.92),
        sharper=normalize(np.log(p.clip(min=1e-10)) * 1.08),
    )


def forecast(run, x, q, y, metric):
    from .companion import dual
    from .prior_batch import calibrate

    preds, info = dual(run, x, q, y, metric, thin=True)
    raw = preds["asymmetric"]
    if metric == "rmse" or not info["active"]:
        alternatives = {k: raw for k in ["logpool", "shared", "cautious", "softer", "sharper"]}
    else:
        counts = np.unique(y, return_counts=True)[1]
        alternatives = combine(
            preds["base"], preds["peer"], counts, 0.75 if info["action"] == "half" else 0.5
        )
    result = dict(original=raw, **alternatives)
    for k, p in alternatives.items():
        result["batch_" + k] = calibrate(p, y.to_numpy(), metric == "rmse")[0]
    return result, info
