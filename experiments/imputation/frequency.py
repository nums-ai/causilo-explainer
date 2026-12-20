"""Expose training density and repeated numeric levels without target statistics."""

import numpy as np
import pandas as pd


def transform(train, query):
    if not train.columns.equals(query.columns):
        raise ValueError("Mismatched inputs")
    if len(train) > 8192 or train.shape[1] > 32:
        return train, query
    a, b = train.copy(), query.copy()
    for j, c in enumerate(train):
        if not pd.api.types.is_numeric_dtype(train[c]):
            continue
        values = train[c].dropna().to_numpy(float)
        levels, counts = np.unique(values, return_counts=True)
        if len(levels) < 6 or len(values) < 64:
            continue
        if counts[counts >= 3].sum() < len(values) * 0.08:
            continue
        name = f"__frequency_{j}"
        if name in train.columns:
            raise ValueError("Reserved feature")
        for frame in (a, b):
            v = frame[c].to_numpy(float)
            # Count other observations only, so an isolated training
            # value and a previously unseen query value have the same code.
            idx = np.searchsorted(levels, v).clip(max=len(levels) - 1)
            support = np.where(levels[idx] == v, counts[idx] - int(frame is a), 0)
            frame[name] = np.where(np.isfinite(v), np.log1p(support), np.nan)
    return a, b
