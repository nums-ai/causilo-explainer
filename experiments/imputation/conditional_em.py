"""Conditional means and posterior variance for partially observed predictors."""

import numpy as np


def posterior(z, cov, *, return_cov=False):
    """Reuse one conditional operator per distinct observed subset."""
    masks, idx, counts = np.unique(np.isfinite(z), axis=0, return_inverse=True, return_counts=True)
    cross = cov[None, :, :] * masks[:, None, :]
    observed = cross * masks[:, :, None] + np.eye(len(cov))[None, :, :] * (~masks)[:, :, None]
    operator = np.linalg.solve(observed, cross.swapaxes(1, 2))
    means = np.einsum("ni,nij->nj", np.nan_to_num(z), operator[idx])
    if return_cov:
        uncertainty = cov * len(z) - np.einsum("k,kij,kjl->il", counts, cross, operator, optimize=True)
        return means, uncertainty
    residual = np.diag(cov) - np.einsum("kij,kji->ki", cross, operator)
    return means, np.maximum(0, residual[idx]) / np.diag(cov)


def transform(train, query):
    """Fit four Gaussian EM updates on predictors only. Leave weak entries missing."""
    if not train.columns.equals(query.columns):
        raise ValueError("Schema mismatch")
    if train.shape[1] > 32 or len(train) > 8192 or len(query) > 8192:
        return train, query
    numeric = train.select_dtypes("number")
    columns = numeric.columns[(numeric.count() >= 32) & (numeric.std() > 1e-10)]
    if len(columns) < 2 or len(columns) > 16:
        return train, query
    a = train[columns].to_numpy(float)
    b = query[columns].to_numpy(float)
    center, scale = np.nanmean(a, 0), np.nanstd(a, 0)
    z = np.clip((a - center) / scale, -5, 5)
    filled = np.nan_to_num(z)
    weights = np.isfinite(z).astype(float)
    covariance = (filled.T @ filled) / np.maximum(1, weights.T @ weights)
    eigen, basis = np.linalg.eigh(covariance)
    covariance = (basis * eigen.clip(min=0.04)) @ basis.T
    for _ in range(4):
        mu, uncertainty = posterior(z, covariance, return_cov=True)
        covariance = (mu.T @ mu + uncertainty) / len(z) + 0.015 * np.eye(len(columns))
        covariance = (covariance + covariance.T) / 2

    def complete(frame, raw):
        mu, variance = posterior(np.clip((raw - center) / scale, -5, 5), covariance)
        eligible = np.isnan(raw) & (variance < 0.5)
        out = frame.copy()
        estimates = np.clip(center + scale * mu, np.nanmin(a, 0), np.nanmax(a, 0))
        out[columns] = np.where(eligible, estimates, raw)
        return out

    return complete(train, a), complete(query, b)


def unchanged(x, q):
    from .companion import thin_context
    from .shortcut import route

    action = route(x.isna(), q.isna())[0]
    if action == "project":
        return True
    a = thin_context(x, q.isna())[0] if action == "half" else x
    u, v = transform(a, q)
    return a.equals(u) and q.equals(v)


def predict(run, x, q, y, metric):
    from .companion import supervised, thin_context
    from .latent_down import reference
    from .shortcut import route
    from .specialist import predict as native

    action = route(x.isna(), q.isna())[0]
    if action == "project":
        base = peer = reference(run, x, q, y, metric)
    else:
        base = native(run, x, q, y, metric, adapt=False)[0]
        a = thin_context(x, q.isna())[0] if action == "half" else x
        a, b = transform(a, q)
        peer = supervised(run, a, b, y, metric)
    return {
        k: base + w * (peer - base)
        for k, w in (
            ("base", 0),
            ("light", 0.25),
            ("equal", 0.5),
            ("asymmetric", 0.75 if action == "half" else 0.5),
            ("peer", 1),
        )
    }, dict(action=action)
