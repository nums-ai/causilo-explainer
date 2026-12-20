"""Recode training outcomes as latent subgroups and marginalize predictions."""

import time

import numpy as np
import pandas as pd


def encode(x, y, discrete):
    values = np.asarray(y)
    if not discrete:
        # Up to sixteen bins. Preserve point masses and estimate within-bin means.
        cuts = np.unique(np.quantile(values, np.arange(1, 16) / 16))
        _, codes = np.unique(np.searchsorted(cuts, values), return_inverse=True)
        if not codes.max():
            codes = (values > values.min()).astype(int)
        means = np.bincount(codes, weights=values) / np.bincount(codes)
        return codes, means
    levels, labels = np.unique(values, return_inverse=True)
    codes = labels.copy()
    destination = list(range(len(levels)))
    if len(levels) < 16:
        # Train-only projection of the observed input. Missing ranks are neutral.
        features = []
        for c in x.columns[:128]:
            col = x[c]
            if pd.api.types.is_numeric_dtype(col):
                features.append(col.rank(pct=True).fillna(0.5).to_numpy() - 0.5)
            else:
                features.append(
                    0.5 * (col == col.value_counts().index[0]).astype(float).to_numpy()
                    if col.count()
                    else np.zeros(len(x))
                )
        z = np.column_stack(features)
        z -= z.mean(0)
        axis = np.random.default_rng(42).normal(size=z.shape[1])
        for _ in range(6):
            axis = z.T @ (z @ axis)
            axis /= np.linalg.norm(axis) + 1e-12
        score = z @ axis
        counts = np.bincount(labels)
        for k in np.argsort(-counts):
            if len(destination) >= 16 or counts[k] < 60:
                break
            idx = np.flatnonzero(labels == k)
            right = idx[score[idx] > np.median(score[idx])]
            if min(len(right), len(idx) - len(right)) >= 20:
                codes[right] = len(destination)
                destination.append(k)
    return codes, np.eye(len(levels))[destination]


def batch(run, contexts, queries, cache):
    from causilo import CausiloClassifier

    if not contexts:
        return {}
    backend = run.backend("classification")
    key = "subgroups"
    if key not in cache:
        cache[key] = CausiloClassifier(**backend.model_options)
    model = cache[key]
    training = {}
    decoding = {}
    start = time.perf_counter()
    for c, (a, y, disc) in contexts.items():
        codes, values = encode(a, y, disc)
        decoding[c] = values
        training[c] = (a, pd.Series(codes, index=a.index))
    model.fit_batched(training)
    run.fit += time.perf_counter() - start
    return {
        c: p @ decoding[c][np.asarray(model.classes_batched_[c], dtype=int)]
        for c, p in model.predict_proba_batched(queries).items()
    }


def impute(run, x, cats, cache):
    contexts, queries = {}, {}
    for j, c in enumerate(x):
        ok = x[c].notna()
        if ok.all() or x[c].nunique() <= 1:
            continue
        z = x.drop(columns=c)
        contexts[c] = (z.loc[ok], x.loc[ok, c], j in cats or x[c].nunique() <= 10)
        queries[c] = z.loc[~ok]
    return {x.columns.get_loc(c): v for c, v in batch(run, contexts, queries, cache).items()}


def predict(run, x, q, y, metric):
    from .shortcut import route

    action, lost = route(x.isna(), q.isna())
    active = (
        q.iloc[:, lost].isna().all(axis=1).to_numpy() if action == "project" else np.zeros(len(q), bool)
    )
    contexts, queries = {}, {}
    disc = metric != "rmse"
    for use in (False, True):
        if not (active == use).any():
            continue
        cols = x.columns[~lost] if use else x.columns
        contexts[str(use)] = (x[cols], y, disc)
        queries[str(use)] = q.loc[active == use, cols]
    out = np.empty((len(q), y.nunique()) if disc else len(q))
    for key, p in batch(run, contexts, queries, run.cache).items():
        out[active == (key == "True")] = p
    return out / out.sum(1, keepdims=True) if disc else out
