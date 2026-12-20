"""A supervised peer fit with stochastic mask augmentation on training rows."""

import numpy as np
import pandas as pd


def predict(x, q, y, metric):
    import xgboost as xgb

    rng = np.random.default_rng(42)
    if x.shape[1] > 512:
        raise ValueError("Pilot feature limit")
    features = []
    for c in x:
        v = pd.concat([x[c], q[c]], ignore_index=True)
        if pd.api.types.is_numeric_dtype(x[c]):
            features.append(v.to_numpy(float)[:, None])
        else:
            idx = x[c].value_counts().index
            codes = idx.get_indexer(v)
            if 2 < len(idx) <= 16:
                block = (codes[:, None] == np.arange(len(idx))).astype(float)
                block[codes < 0] = np.nan
            else:
                block = np.where(codes >= 0, codes, np.nan)[:, None]
            features.append(block)
    z = np.hstack(features).astype(np.float32)
    n = len(x)
    rows = rng.choice(n, min(n, 8192), replace=False)
    flags = q.isna().to_numpy()
    prev = x.isna().mean().to_numpy()
    target = flags.mean(0)
    keep = np.clip((target - prev) / np.maximum(1 - prev, 1e-10) / np.maximum(target, 1e-10), 0, 1)
    masks = flags[rng.integers(len(q), size=len(rows))] & (rng.random((len(rows), x.shape[1])) < keep)
    positions = np.flatnonzero(masks.any(1))
    aug = z[rows[positions]].copy()
    aug[np.repeat(masks[positions], [a.shape[1] for a in features], axis=1)] = np.nan
    data = np.vstack([z[rows], aug])
    labels = np.r_[rows, rows[positions]]
    reg = metric == "rmse"
    model = (xgb.XGBRegressor if reg else xgb.XGBClassifier)(
        n_estimators=96,
        max_depth=5,
        learning_rate=0.1,
        colsample_bytree=0.8,
        subsample=0.85,
        max_bin=128,
        tree_method="hist",
        random_state=42,
        n_jobs=3,
    )
    if reg:
        model.fit(data, y.to_numpy(float)[labels])
        return model.predict(z[n:]).astype(float)
    classes, ids = np.unique(y, return_inverse=True)
    if len(np.unique(ids[labels])) != len(classes):
        raise ValueError("Missing class")
    model.fit(data, ids[labels])
    p = model.predict_proba(z[n:]).astype(float)
    return p / p.sum(1, keepdims=True)
