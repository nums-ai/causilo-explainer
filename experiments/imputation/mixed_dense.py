"""Combine dense CPU corrections with the existing sparse GPU predictions."""

import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from .compact import refine
from .mixed_boost import adjust
from .neighborhood import small_trees


def dense_models(x, q, base, limit):
    import xgboost as xgb

    n = len(x)
    dense = x.select_dtypes(include="number")
    names = list(dense.columns[dense.count() > 0.2 * n])
    features = {}
    for c in x:
        if c in names:
            features[c] = np.concatenate([x[c], q[c]]).astype(np.float32)
        elif not pd.api.types.is_numeric_dtype(x[c]):
            lev = x[c].value_counts().index
            v = lev.get_indexer(pd.concat([x[c], q[c]], ignore_index=True))
            features[c] = np.where(v >= 0, v, np.nan).astype(np.float32)
    rng = np.random.default_rng(321)
    done = 0
    out = base.copy()
    for c in names:
        if time.perf_counter() > limit:
            break
        train = np.flatnonzero(x[c].notna())
        if len(train) > 18000:
            train = rng.choice(train, 18000, replace=False)
        rows = np.flatnonzero(q[c].isna())
        if not len(rows) or len(features) < 2:
            continue
        inputs = np.column_stack([v for k, v in features.items() if k != c])
        y = features[c][train]
        model = xgb.XGBRegressor(
            n_estimators=42,
            max_depth=6,
            n_jobs=3,
            colsample_bytree=0.75,
            learning_rate=0.16,
            random_state=42,
            tree_method="hist",
            max_bin=64,
        )
        model.fit(inputs[train], y)
        out.iloc[rows, out.columns.get_loc(c)] = model.predict(inputs[n + rows]).clip(y.min(), y.max())
        done += 1
    return out, done


def shared_missing(x):
    """Count identical, partially observed masks using training predictors alone."""
    gaps = x.isna().to_numpy()
    rate = gaps.mean(0)
    keep = (rate > 0.1) & (rate < 0.8)
    if not keep.any():
        return 0
    encoded = np.packbits(gaps[:, keep].T, axis=1)
    return int(np.unique(encoded, axis=0, return_counts=True)[1].max())


def update(x, q, base, stop, skip_dense=False):
    categories, n = adjust(x, q, base, stop, expanded=True)
    if skip_dense:
        return categories, n, 0
    dense, k = dense_models(x, q, base, stop)
    numeric = x.select_dtypes(include="number")
    names = numeric.columns[numeric.count() > 0.2 * len(x)]
    categories[names] = (dense[names] + base[names]) / 2
    return categories, n, k


def solve(run, x, q, device, start, *, guard=False):
    overlap = shared_missing(x) if guard else 0
    initial, trees = small_trees(x, q, start + 16, sparse_fallback="median")
    base = initial["trees"]
    elapsed = time.perf_counter() - start
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(update, x, q, base, start + 49, overlap >= 3)
        out, n, cells = refine(
            run, x, q, base, start + 46, share=True, max_targets=128, max_features=48, max_queries=512
        )
        adjusted, nominal, dense = future.result()
    cols = x.columns[
        (x.count() > 0.2 * len(x)) | ~x.columns.isin(x.select_dtypes(include="number").columns)
    ]
    out[cols] = adjusted[cols]
    if out.isna().to_numpy().any():
        raise ValueError("Incomplete")
    obs = q.notna().to_numpy()
    np.testing.assert_array_equal(q.to_numpy()[obs], out.to_numpy()[obs])
    return {"blended": out}, dict(
        shared_columns=overlap if guard else None,
        trees=trees,
        boosted=nominal,
        dense=dense,
        base_seconds=elapsed,
        tfm_targets=n,
        tfm_queries=cells,
    )
