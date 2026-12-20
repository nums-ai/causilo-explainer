"""Explore interactions between native missing handling and tree splits."""

import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import OrdinalEncoder

from .batch_policy import resample
from .confidence import outputs
from .rq2 import aligned_probabilities, loss_metrics


def tree(x, q, y, reg):
    cats = ~x.dtypes.apply(pd.api.types.is_numeric_dtype)

    def numeric(frame):
        return frame.loc[:, ~cats].to_numpy(float)

    a, b = numeric(x), numeric(q)
    if cats.any():
        encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan)
        a = np.column_stack([a, encoder.fit_transform(x.loc[:, cats])])
        b = np.column_stack([b, encoder.transform(q.loc[:, cats])])
    cls = HistGradientBoostingRegressor if reg else HistGradientBoostingClassifier
    model = cls(
        max_iter=80, max_leaf_nodes=15, l2_regularization=1, random_state=42, categorical_features=None
    )
    model.fit(a, y)
    if reg:
        return model.predict(b)
    return aligned_probabilities(pd.DataFrame(model.predict_proba(b), columns=model.classes_), y)


def select_weight(run, x, y, missing, metric):
    reg = metric == "rmse"
    splitter = KFold if reg else StratifiedKFold
    risks = {w: [] for w in (0.0, 0.1, 0.25, 0.4, 0.5)}
    for i, (train, valid) in enumerate(splitter(n_splits=3, shuffle=True, random_state=42).split(x, y)):
        a, u = x.iloc[train], y.iloc[train]
        b = resample(x.iloc[valid], missing.to_numpy(), 100 + i, True)
        p = outputs(run, a, b, u, metric, True)
        t = tree(a, b, u, reg)
        for w in risks:
            risks[w].append(
                loss_metrics((1 - w) * p + w * t, y.iloc[valid], u, "rmse" if reg else "log_loss")[
                    "loss"
                ]
            )
    best = min(risks, key=lambda w: np.mean(risks[w]))
    if np.mean(risks[best]) >= 0.998 * np.mean(risks[0.0]):
        best = 0.0
    return best, risks


def score(run, x, q, y, v, metric):
    start = time.perf_counter()
    w, risks = select_weight(run, x, y, q.isna(), metric)
    selection = time.perf_counter() - start
    p = outputs(run, x, q, y, metric, True)
    t = tree(x, q, y, metric == "rmse")
    return dict(
        weight=w,
        oof=risks,
        selection_seconds=selection,
        tree_loss=loss_metrics(t, v, y, metric)["loss"],
        base_loss=loss_metrics(p, v, y, metric)["loss"],
        **loss_metrics((1 - w) * p + w * t, v, y, metric),
    )
