"""Batch sensitivity to selection on unavailable values, assuming stable marginals."""

import numpy as np


def correction(x, q, y, reg):
    from .dropout import propensities

    if not x.index.equals(y.index) or y.isna().any():
        raise ValueError("Training outcomes must be aligned")
    if max(len(x), len(q)) > 8192 or x.shape[1] > 64:
        raise ValueError("Outside batch pilot")
    flat, biased, slope = propensities(x, q)
    # Missing predictors add a likelihood ratio relative to flat dropout.
    # Estimate the first-order covariance of the response with that ratio,
    # removing the component explained by still-visible predictors.
    ratio = np.divide(biased - flat, flat, out=np.zeros_like(flat), where=flat > 0.05)
    ratio -= ratio.mean(0)
    target = (
        y.to_numpy(float)[:, None] if reg else np.eye(y.nunique())[np.unique(y, return_inverse=True)[1]]
    )
    cov = ratio.T @ ratio / len(x)
    cross = ratio.T @ (target - target.mean(0)) / len(x)
    patterns, ids = np.unique(q.isna().to_numpy(), axis=0, return_inverse=True)
    raw = patterns @ cross
    out = raw.copy()
    if slope and len(patterns) <= 2048:
        system = cov + np.diag(0.03 + 0.15 * cov.diagonal())
        for i, missing in enumerate(patterns):
            visible = ~missing
            if missing.any() and visible.any():
                weights = np.linalg.solve(
                    system[np.ix_(visible, visible)], cov[np.ix_(visible, missing)].sum(1)
                )
                out[i] -= weights @ cross[visible]
    else:
        out[:] = 0
    return raw[ids], out[ids], slope


def adjust(base, delta, y, reg):
    if reg:
        scale = y.std(ddof=0)
        pred = (base + np.clip(delta[:, 0], -0.4 * scale, 0.4 * scale)).clip(y.min(), y.max())
        return np.where(delta[:, 0] == 0, base, pred)
    prior = np.unique(y, return_counts=True)[1] / len(y)
    post = base * np.exp(np.clip(delta / (prior + 0.02), -0.75, 0.75))
    return post / post.sum(1, keepdims=True)


def forecast(run, x, q, y, metric):
    from .record_match import baseline

    base = baseline(run, x, q, y, metric)
    reg = metric == "rmse"
    raw, conditional, slope = correction(x, q, y, reg)
    result = {"original": base}
    for k, delta in (("marginal", raw), ("conditional", conditional), ("half", conditional / 2)):
        result[k] = adjust(base, delta, y, reg) if slope else base
    return result, dict(affected=int(np.any(conditional != 0, axis=1).sum()), slope=slope)


def eligible(x, q, y, metric):
    from .shortcut import route

    return (
        max(len(x), len(q)) <= 8192
        and x.shape[1] <= 64
        and (metric == "rmse" or y.nunique() <= 10)
        and route(x.isna(), q.isna())[0] == "half"
    )


def predict(run, x, q, y, metric, pool):
    """Transductive sensitivity only. Never pass the scenario to the predictor."""
    from .differences import predict as incumbent

    base, stats = incumbent(run, x, q, y, metric, pool)
    if not eligible(x, q, y, metric):
        return base, stats
    _, delta, slope = correction(x, q, y, metric == "rmse")
    if not slope or not delta.any():
        return base, stats
    return adjust(base, delta / 2, y, metric == "rmse"), dict(**stats, selection_slope=slope)


def measure_case(meta, cache, x, q, y, v, metric, pool):
    from .common import measure, record
    from .differences import predict as incumbent
    from .dropout import propensities
    from .rq2 import loss_metrics

    if not eligible(x, q, y, metric) or not propensities(x, q)[2]:
        record(**meta, method="preserve", replay="differences")
        return

    def score(run):
        run.cache = cache
        base, stats = incumbent(run, x, q, y, metric, pool)
        _, delta, slope = correction(x, q, y, metric == "rmse")
        half = adjust(base, delta / 2, y, metric == "rmse") if slope and delta.any() else base
        return dict(
            slope=slope,
            affected=int(np.any(delta != 0, axis=1).sum()),
            variants={
                k: loss_metrics(p, v, y, metric) for k, p in dict(original=base, half=half).items()
            },
            peer_peak=stats.get("peer_peak", 0),
        )

    measure(dict(**meta, method="selection_extra"), score, repeats=0)
