"""Mask-only sensitivity analysis for correlated missing indicators."""

import numpy as np
import pandas as pd


def alignment(train, missing):
    if not train.columns.equals(missing.columns) or any(t != np.dtype(bool) for t in missing.dtypes):
        raise ValueError("Expected boolean query mask aligned with training columns")
    numeric = train.select_dtypes("number").iloc[:8192]
    if numeric.shape[1] > 128 or numeric.shape[1] < 2 or len(missing) < 32:
        return 0.0
    weights = numeric.corr(method="spearman", min_periods=20).to_numpy()
    joint = missing[numeric.columns].corr().to_numpy()
    valid = np.triu(np.isfinite(weights * joint), 1)
    scale = np.linalg.norm(weights[valid])
    return float((weights[valid] @ joint[valid]) * np.sqrt(len(missing) - 1) / max(1, scale))


def reorder(x, extra, strength):
    """Redistribute added gaps while conserving their realized column totals."""
    if not strength:
        return extra
    flags = (extra.isna() & x.notna()).to_numpy(copy=True)
    rng = np.random.default_rng(2026)
    for c in x.select_dtypes("number"):
        j = x.columns.get_loc(c)
        count = flags[:, j].sum()
        if not count:
            continue
        ranks = x[c].rank(pct=True).to_numpy()
        score = strength * (ranks - 0.5) + rng.logistic(size=len(x))
        score[~np.isfinite(ranks)] = -np.inf
        flags[:, j] = False
        flags[np.argpartition(score, -count)[-count:], j] = True
    return x.mask(flags)


def augment(x, y, missing, direction):
    from .batch_policy import resample

    extra = resample(x, missing.to_numpy(), 42, True)
    extra = reorder(x, extra, direction)
    selected = np.flatnonzero((extra.isna() & x.notna()).any(axis=1))
    remove = np.random.default_rng(42).choice(selected, size=len(selected) // 2, replace=False)
    take = np.setdiff1d(selected, remove)
    return pd.concat([x, extra.iloc[take]], ignore_index=True), pd.concat(
        [y, y.iloc[take]], ignore_index=True
    )
