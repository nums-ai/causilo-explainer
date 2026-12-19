"""Allocate batched model calls by signal measured on observed numeric features."""

import numpy as np
import pandas as pd


def plan(frame, fraction=0.55):
    x = frame.to_numpy(float)
    if not np.isfinite(x).any(axis=0).all():
        raise ValueError("Empty target column")
    q1, med, q3 = np.nanpercentile(x, [25, 50, 75], axis=0)
    spread = q3 - q1
    robust = (np.nanmax(x, axis=0) - np.nanmin(x, axis=0)) > 12 * spread
    low = med - 3 * spread
    high = med + 3 * spread
    clean = np.where(robust, np.clip(x, low, high), x)
    center = np.nanmean(clean, axis=0)
    scale = np.nanstd(clean, axis=0)
    z = np.nan_to_num((clean - center) / np.maximum(scale, 1e-12))
    gram = z.T @ z
    precision = np.linalg.inv(gram + np.eye(len(med)) * max(1, len(frame) * 0.12))
    ridge = center - (z @ precision / np.diag(precision) - z) * scale
    ridge = np.clip(ridge, np.nanmin(clean, axis=0), np.nanmax(clean, axis=0))
    fallback = np.where(robust, med, ridge)
    corr = pd.DataFrame(clean).corr(method="spearman", min_periods=8).fillna(0).to_numpy(copy=True)
    np.fill_diagonal(corr, 0)
    strength = np.abs(corr).max(axis=1)
    missing = frame.isna().any(axis=0).to_numpy()
    priority = np.where(missing & ~robust, strength, -1)
    order = np.argsort(-priority, kind="stable")
    selected = order[priority[order] >= 0][: int(np.ceil(fraction * missing.sum()))]
    return np.where(np.isnan(x), fallback, x), selected, robust


def complete(run, model, frame, fraction=0.55):
    result, selected, robust = plan(frame, fraction)
    if len(selected):
        cols = frame.columns[selected]
        values = model.predict(run, frame, [], 1, targets=set(cols))
        result[:, selected] = values.loc[:, cols].to_numpy(float)
    return result, len(selected), int(robust.sum())
