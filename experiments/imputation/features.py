"""Train-fitted representations of the non-target columns for OpenML development."""

import numpy as np
import pandas as pd


def transform(train, query, variant):
    if variant == "contrasts":
        from .contrasts import transform as contrast_features

        return contrast_features(train, query)
    if variant not in ("nominal", "rank", "robust", "ratio"):
        raise ValueError(variant)
    a, b = train.copy(), query.copy()
    numeric = []
    for c in train:
        if isinstance(train[c].dtype, pd.CategoricalDtype):
            levels = sorted(train[c].dropna().unique().tolist())
            dtype = pd.CategoricalDtype([str(k) for k in levels])
            for frame in (a, b):
                frame[c] = frame[c].astype(object).map(str, na_action="ignore").astype(dtype)
            continue
        numeric.append(c)
        ref = np.sort(train[c].dropna().to_numpy(float))
        if not len(ref):
            continue
        if variant == "rank":
            for frame in (a, b):
                v = frame[c].to_numpy(float)
                p = (np.searchsorted(ref, v, "left") + np.searchsorted(ref, v, "right")) / (2 * len(ref))
                frame[c] = np.where(np.isfinite(v), p, np.nan)
        if variant == "robust":
            lo, med, hi = np.quantile(ref, [0.25, 0.5, 0.75])
            scale = hi - lo or np.std(ref) or 1
            for frame in (a, b):
                frame[c] = np.arcsinh((frame[c] - med) / scale)
    if variant == "ratio":
        eligible = [c for c in numeric if train[c].min() > 0 and train[c].nunique() >= 8]
        corr = train[eligible].corr(method="spearman", min_periods=25)
        pairs = [
            (corr.loc[c, d], c, d) for c in eligible for d in eligible if c < d and corr.loc[c, d] > 0.5
        ]
        for j, (_, c, d) in enumerate(sorted(pairs, reverse=True)[:6]):
            for frame in (a, b):
                frame[f"logratio_{j}"] = np.log(frame[c].where(frame[c] > 0)) - np.log(
                    frame[d].where(frame[d] > 0)
                )
    return a, b


def consensus(predictions, x, cats):
    stack = np.stack(predictions)
    result = stack[0].copy()
    for j, c in enumerate(x):
        rows = x[c].isna().to_numpy()
        block = stack[:, rows, j]
        if j in cats:
            for values in block:
                agree = (block == values).sum(axis=0) > len(stack) // 2
                result[rows, j] = np.where(agree, values, result[rows, j])
        else:
            uncertain = np.ptp(block, axis=0) > 0.1 * x[c].std(ddof=0)
            result[rows, j] = np.where(uncertain, np.median(block, axis=0), block[0])
    return result
