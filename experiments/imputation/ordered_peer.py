"""Long-table companion retaining categorical identities instead of truncating rows."""

import time

import numpy as np
import pandas as pd

from .companion import thin_context
from .shortcut import route
from .specialist import predict
from .wide_peer import fuse


def encode(train, query):
    if not train.columns.equals(query.columns):
        raise ValueError("Unaligned predictors")
    a, b = train.copy(), query.copy()
    cats = []
    for c in train:
        if not pd.api.types.is_numeric_dtype(train[c]):
            levels = pd.Index(train[c].dropna().unique())
            for frame in (a, b):
                frame[c] = levels.get_indexer(frame[c]).astype("int32")
            cats.append(c)
    return a, b, cats


def fit_peer(x, q, y, metric):
    from catboost import CatBoostClassifier, CatBoostRegressor

    a, b, cats = encode(x, q)
    reg = metric == "rmse"
    model = (CatBoostRegressor if reg else CatBoostClassifier)(
        iterations=180,
        depth=6,
        learning_rate=0.10,
        l2_leaf_reg=4,
        random_seed=42,
        cat_features=cats,
        thread_count=4,
        verbose=False,
        allow_writing_files=False,
        max_ctr_complexity=2,
        counter_calc_method="SkipTest",
    )
    if reg:
        model.fit(a, y.to_numpy(float))
        return model.predict(b, thread_count=4)
    _, labels = np.unique(y, return_inverse=True)
    model.fit(a, labels)
    return model.predict_proba(b, thread_count=4)


def forecast(run, x, q, y, metric):
    if len(x) > 50000 or len(q) > 20480 or x.shape[1] > 64:
        raise ValueError("Outside pilot budget")
    action = route(x.isna(), q.isna())[0]
    if action == "project":
        raise ValueError("Retain original projected expert")
    base = predict(run, x, q, y, metric, adapt=False)[0]
    start = time.perf_counter()
    train = thin_context(x, q.isna())[0] if action == "half" else x
    peer = fit_peer(train, q, y, metric)
    run.calls += 1
    outputs = {"base": base, "peer": peer}
    for k, w in (("light", 0.25), ("equal", 0.5)):
        outputs[k] = base + w * (peer - base) if metric == "rmse" else fuse(base, peer, w)
    return outputs, dict(action=action, context=len(x), extra_seconds=time.perf_counter() - start)
