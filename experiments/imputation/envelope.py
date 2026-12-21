"""Project predictions into intersections of observed pairwise support bands."""

import numpy as np


def bounds(x, cats):
    # Fixed symmetric directions in standardized units. Each intercept
    # is fitted only on rows with both coordinates observed.
    z = x.to_numpy(float)
    n, d = z.shape
    if n > 2048 or d > 32:
        raise ValueError("Small-table experiment only")
    keep = [i for i in range(d) if i not in cats and x.iloc[:, i].nunique() > 10]
    lo, hi = np.full_like(z, -np.inf), np.full_like(z, np.inf)
    slopes = np.array([0.125, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 8.0])
    slopes = np.r_[slopes, -slopes]
    for i in keep:
        for j in keep:
            if i == j:
                continue
            observed = np.isfinite(z[:, i]) & np.isfinite(z[:, j])
            missing = ~np.isfinite(z[:, i]) & np.isfinite(z[:, j])
            if observed.sum() < 128 or not missing.any():
                continue
            a, b = z[observed, j], z[observed, i]
            if a.std() == 0 or b.std() == 0 or max(np.unique(b, return_counts=True)[1]) > 0.65 * len(b):
                continue
            u, v = a - a.mean(), b - b.mean()
            corr = u @ v / (np.linalg.norm(u) * np.linalg.norm(v))
            if abs(corr) < 0.45:
                continue
            m = np.r_[slopes, corr, 1 / corr] * b.std() / a.std()
            residual = b[:, None] - a[:, None] * m
            use = missing & (z[:, j] >= a.min()) & (z[:, j] <= a.max())
            if use.any():
                shift = z[use, j, None] * m
                # Expand by the largest change in each face when one
                # supporting observation is left out.
                ends = np.partition(residual, [0, 1, len(a) - 2, len(a) - 1], axis=0)
                pad = 0.015 * b.std()
                lower = ends[0] - (ends[1] - ends[0])
                upper = ends[-1] + (ends[-1] - ends[-2])
                lo[use, i] = np.maximum(lo[use, i], (shift + lower).max(1) - pad)
                hi[use, i] = np.minimum(hi[use, i], (shift + upper).min(1) + pad)
    invalid = lo > hi
    lo[invalid], hi[invalid] = -np.inf, np.inf
    return lo, hi


def adjust(x, cats, samples, baseline):
    lo, hi = bounds(x, cats)
    arms = {k: baseline.copy() for k in ("original", "point", "posterior", "light")}
    eligible = changed = 0
    for j, values in samples.items():
        if j in cats or not np.isfinite(lo[:, j]).any():
            continue
        obs = x.iloc[:, j].to_numpy(float)
        rows = np.isnan(obs)
        seen = obs[~rows]
        scale = 0.10 * seen.std()
        low, high = lo[rows, j], hi[rows, j]
        pred = baseline[rows, j]
        samples_j = np.clip(values, seen.min(), seen.max())
        point = pred.clip(low, high) - pred
        delta = (samples_j.clip(low[:, None], high[:, None]) - samples_j).mean(1)
        eligible += int(np.isfinite(low).sum())
        changed += int((abs(delta) > scale * 0.01).sum())
        for name, step in (("point", point), ("posterior", delta), ("light", 0.25 * delta)):
            arms[name][rows, j] = (pred + step.clip(-scale, scale)).clip(seen.min(), seen.max())
    return arms, dict(banded=eligible, shifted=changed)
