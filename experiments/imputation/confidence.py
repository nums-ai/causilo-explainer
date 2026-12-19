"""Development-only calibration from three validation folds and query masks."""

import numpy as np
from sklearn.model_selection import KFold, StratifiedKFold

from .batch_policy import resample
from .hybrid import decision
from .rq2 import loss_metrics
from .specialist import predict
from .supplement import augment


def outputs(run, x, q, y, metric, adapt):
    mode = decision(x.isna(), q.isna()) if adapt else "native"
    p, _ = predict(run, x, q, y, metric, adapt=mode == "specialist")
    if mode == "blend":
        z, u = augment(x, y, q.isna())
        other, _ = predict(run, z, q, u, metric, adapt=False)
        p = (p + other) / 2
    return p


def calibrate(p, rate, prior, scale, reg):
    weight = np.minimum(1.0, 2 * rate) * scale
    if reg:
        return p + weight * (prior - p)
    if scale < 0:
        prob = np.maximum(p, 1e-12) ** (1 / (1 - weight[:, None]))
        return prob / prob.sum(axis=1, keepdims=True)
    return p + weight[:, None] * (prior - p)


def fit_scale(run, x, y, missing, metric, adapt):
    reg = metric == "rmse"
    splitter = KFold if reg else StratifiedKFold
    grid = [0.0, 0.025, 0.05, 0.1, 0.2, 0.35]
    if not reg:
        grid.extend([-0.1, -0.2, -0.4, -0.8])
    risks = {w: [] for w in grid}
    for i, (train, valid) in enumerate(splitter(n_splits=3, shuffle=True, random_state=42).split(x, y)):
        a, u = x.iloc[train], y.iloc[train]
        q = resample(x.iloc[valid], missing.to_numpy(), 100 + i, True)
        rate = q.isna().mean(axis=1).to_numpy()
        p = outputs(run, a, q, u, metric, adapt)
        prior = (
            u.mean() if reg else u.value_counts(normalize=True).reindex(sorted(u.unique())).to_numpy()
        )
        for scale in grid:
            adjusted = calibrate(p, rate, prior, scale, reg)
            loss = loss_metrics(adjusted, y.iloc[valid], u, "rmse" if reg else "log_loss")["loss"]
            risks[scale].append(loss)
    best = min(risks, key=lambda w: np.mean(risks[w]))
    if np.mean(risks[best]) >= 0.998 * np.mean(risks[0.0]):
        best = 0.0
    return best, risks


def score(run, x, q, y, v, metric, adapt):
    scale, risks = fit_scale(run, x, y, q.isna(), metric, adapt)
    reg = metric == "rmse"
    p = outputs(run, x, q, y, metric, adapt)
    prior = y.mean() if reg else y.value_counts(normalize=True).reindex(sorted(y.unique())).to_numpy()
    calibrated = calibrate(p, q.isna().mean(axis=1).to_numpy(), prior, scale, reg)
    return dict(
        scale=scale,
        risks=risks,
        raw_loss=loss_metrics(p, v, y, metric)["loss"],
        **loss_metrics(calibrated, v, y, metric),
    )
