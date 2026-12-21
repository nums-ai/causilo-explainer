"""Revisit near-ties using a binary model trained solely on the competing classes."""

import time

import numpy as np
import pandas as pd


def options(prob, counts):
    k = prob.shape[1]
    if k < 3 or len(prob) < 10:
        return
    pair = np.sort(np.argpartition(-prob, 1, axis=1)[:, :2], axis=1)
    scores = np.take_along_axis(prob, pair, axis=1)
    mask = (scores.sum(1) >= 0.55) & (np.abs(scores[:, 0] - scores[:, 1]) <= 0.2)
    key = pair[:, 0] * k + pair[:, 1]
    for code in np.unique(key[mask]):
        i, j = divmod(int(code), k)
        rows = mask & (key == code)
        if min(counts[i], counts[j]) >= 48 and rows.sum() >= 10:
            yield i, j, rows


def refine(run, x, cats, cache, base, samples, peer):
    from .companion import pool

    alternatives = {name: base.copy() for name in ("original", "light", "half", "replace")}
    work = []
    for j in cats:
        if j not in samples:
            continue
        obs = x.iloc[:, j].dropna().to_numpy(float)
        levels, counts = np.unique(obs, return_counts=True)
        p = pool(samples[j], peer[j], "geometric")
        p /= p.sum(1, keepdims=True)
        for a, b, rows in options(p, counts):
            pair = p[rows][:, [a, b]]
            weight = pair.min(1).sum() / len(p)
            work.append((weight, j, levels[[a, b]], rows, pair))
    work.sort(key=lambda item: -item[0])
    threshold = work[4][0] if len(work) > 4 else 0
    jobs, queries, info = {}, {}, {}
    for weight, j, labels, rows, prior in work:
        if weight <= threshold:
            break
        key = str(len(jobs))
        col = x.columns[j]
        z = x.drop(columns=col)
        vals = x[col].to_numpy(float)
        seen = np.isin(vals, labels)
        query = np.flatnonzero(np.isnan(vals))[rows]
        jobs[key] = z.loc[seen], pd.Series((vals[seen] == labels[1]).astype(int), index=z.index[seen])
        queries[key] = z.iloc[query]
        info[key] = j, query, labels, prior / prior.sum(1, keepdims=True)
    if jobs:
        model = cache["classification"]
        run.calls += 1
        start = time.perf_counter()
        model.fit_batched(jobs)
        run.fit += time.perf_counter() - start
        for key, values in model.predict_proba_batched(queries).items():
            j, query, labels, p = info[key]
            q = values[:, np.argsort(model.classes_batched_[key])]
            for name, w in (("light", 0.25), ("half", 0.5), ("replace", 1.0)):
                combined = (1 - w) * p + w * q
                alternatives[name][query, j] = labels[combined.argmax(1)]
    return alternatives, dict(pairs=len(jobs), cells=sum(len(q) for q in queries.values()))
