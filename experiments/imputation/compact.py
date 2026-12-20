"""Bounded mixed-table correction after low-cost simultaneous reconstruction."""

import time

import numpy as np
import pandas as pd

from .conditional import moments
from .neighborhood import small_trees


def plan(x, q, max_targets=64, max_rows=1024, max_features=48, max_queries=768):
    # All ranking statistics are learned from train. Query routing uses
    # only its own availability and the per-target fixed batch capacity.
    train = x.select_dtypes(include="number")
    a = train.to_numpy(float)
    b = q[train.columns].to_numpy(float)
    valid = np.isfinite(a)
    freq = valid.mean(0)
    support = valid.astype(float).T @ valid
    corr = moments(a)[0]
    rho = moments(train.rank(pct=True).to_numpy())[0]
    strength = np.maximum(abs(corr), abs(rho)) * np.sqrt(support / (support + 60))
    np.fill_diagonal(strength, -np.inf)
    priority = strength.max(1)
    varying = np.nanstd(a, axis=0) > 0
    priority = np.where(varying & (freq < 0.2) & (priority > 0.15), priority, -1)
    rng = np.random.default_rng(42)
    for j in np.argsort(-priority)[:max_targets]:
        if priority[j] < 0:
            break
        rows = np.flatnonzero(valid[:, j])
        if len(rows) < 32:
            continue
        if len(rows) > max_rows:
            rows = rng.choice(rows, size=max_rows, replace=False)
        test = np.flatnonzero(~np.isfinite(b[:, j]))
        if not len(test):
            continue
        cols = np.argsort(-strength[j])[: min(max_features, len(freq) - 1)]
        if len(test) > max_queries:
            availability = support[j, cols] / valid[:, j].sum() - freq[cols]
            likelihood = np.isfinite(b[np.ix_(test, cols)]).astype(float) @ availability
            test = test[np.argsort(-likelihood, kind="stable")[:max_queries]]
        yield train.columns[j], test, a[np.ix_(rows, cols)], a[rows, j], b[np.ix_(test, cols)]


def refine(run, x, q, base, stop, *, share=False, **budget):
    from causilo import CausiloRegressor

    out = base.copy()
    jobs = list(plan(x, q, **budget))
    completed = 0
    queries = 0
    for start in range(0, len(jobs), 32):
        if time.perf_counter() > stop:
            break
        batch = jobs[start : start + 32]
        opts = run.backend("regression").model_options
        if not share or start == 0:
            model = CausiloRegressor(**opts)
        before = time.perf_counter()
        model.fit_batched({c: (a, y) for c, _, a, y, _ in batch})
        run.fit += time.perf_counter() - before
        result = model.predict_batched({c: b for c, _, _, _, b in batch})
        for c, idx, _, _, _ in batch:
            out.iloc[idx, out.columns.get_loc(c)] = result[c]
            queries += len(idx)
        completed += len(batch)
    return out, completed, queries


def forests(x, q, stop):
    from sklearn.ensemble import ExtraTreesClassifier

    levels = [x[c].value_counts().index for c in x]
    a = np.stack([lev.get_indexer(x[c]) for c, lev in zip(x, levels, strict=True)], axis=1).astype(float)
    b = np.stack([lev.get_indexer(q[c]) for c, lev in zip(x, levels, strict=True)], axis=1).astype(float)
    a[a < 0] = np.nan
    corr = moments(a)[0]
    np.fill_diagonal(corr, np.nan)
    features = np.argsort(-np.abs(corr), axis=1)[:, : min(32, len(levels) - 1)]
    data = np.vstack([np.nan_to_num(a, nan=-1.0), b]).astype(np.float32)
    arr = q.to_numpy(copy=True)
    completed = 0
    for j, lev in enumerate(levels):
        test = np.flatnonzero(q.iloc[:, j].isna().to_numpy())
        pred = np.zeros(len(test), dtype=int)
        rows = np.flatnonzero(np.isfinite(a[:, j]))
        if len(test) and time.perf_counter() < stop:
            if len(rows) > 3072:
                rows = np.random.default_rng(42).choice(rows, size=3072, replace=False)
            model = ExtraTreesClassifier(
                n_estimators=12, max_depth=18, max_features=0.65, random_state=42, n_jobs=1
            )
            model.fit(data[np.ix_(rows, features[j])], a[rows, j])
            pred = model.predict(data[np.ix_(test + len(x), features[j])]).astype(int)
            completed += 1
        arr[test, j] = lev.take(pred).to_numpy()
    return pd.DataFrame(arr, index=q.index, columns=q.columns), completed


def run_case(run, x, q):
    start = time.perf_counter()
    if not len(x.select_dtypes(include="number").columns) and all(x[c].nunique() == 2 for c in x):
        p, count = forests(x, q, start + 45)
        frames = {"forest": p}
        info = dict(trees=count, tfm_targets=0)
    else:
        outputs, count = small_trees(x, q, start + 22)
        elapsed = time.perf_counter() - start
        p, n, queries = refine(run, x, q, outputs["trees"], start + 45)
        frames = {**outputs, "compact": p}
        info = dict(trees=count, base_seconds=elapsed, tfm_targets=n, tfm_queries=queries)
    for out in frames.values():
        if out.isna().any().any():
            raise ValueError("Incomplete predictions")
        keep = q.notna().to_numpy()
        np.testing.assert_array_equal(out.to_numpy()[keep], q.to_numpy()[keep])
    return frames, info
