"""Transductive sensitivity to stable label marginals, using predictions only."""

import numpy as np


def calibrate(p, train_y, regression):
    if len(p) < 32 or not np.isfinite(p).all():
        return p.copy(), p.copy()
    if regression:
        # A batch offset can also reflect real covariate shift. Subtract only
        # the excess above one standard error for the conservative variant.
        offset = np.mean(train_y) - p.mean()
        width = np.std(train_y) * np.sqrt(1 / len(train_y) + 1 / len(p))
        bounded = np.sign(offset) * np.clip(abs(offset) - width, 0, 2 * width)
        return p + bounded, p + offset
    prior = np.unique(train_y, return_counts=True)[1] / len(train_y)
    if p.shape[1] != len(prior):
        raise ValueError("Label vocabulary mismatch")

    def rake(weight):
        target = p.mean(0) + weight * (prior - p.mean(0))
        z = p.clip(1e-10, 1.0)
        for _ in range(12):
            z *= target / z.mean(0).clip(min=1e-10)
            z /= z.sum(axis=1, keepdims=True)
        return z

    # Reweight by predictive uncertainty rather than enforcing the prior
    # when the observed batch is almost separable.
    uncertainty = np.mean((p * (1 - p)).sum(1))
    variation = max(1e-10, 1 - prior @ prior)
    return rake(min(0.8, uncertainty / variation)), rake(1.0)


def forecast(run, x, q, y, metric):
    from .companion import dual

    preds, details = dual(run, x, q, y, metric, thin=True)
    base = preds["asymmetric"]
    soft, full = calibrate(base, y.to_numpy(), metric == "rmse")
    return dict(original=base, soft=soft, full=full, half=(base + full) * 0.5), details
