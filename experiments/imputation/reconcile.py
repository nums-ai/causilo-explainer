"""Reconcile fine conditional predictions with a separate coarse-label classifier."""

import time

import numpy as np
import pandas as pd


def tilt(prob, membership, coarse, strength):
    implied = prob @ membership
    ratios = ((coarse + 1e-4) / (implied + 1e-4)).clip(0.1, 10) ** strength
    p = prob * (ratios @ membership.T)
    return p / p.sum(axis=1, keepdims=True)


def integrate(samples, edges, coarse, strength):
    codes = np.searchsorted(edges, samples)
    flat = codes + np.arange(len(samples))[:, None] * coarse.shape[1]
    freq = np.bincount(flat.ravel(), minlength=coarse.size).reshape(coarse.shape) / samples.shape[1]
    ratios = ((coarse + 1e-4) / (freq + 1e-4)).clip(0.1, 10) ** strength
    weights = np.take_along_axis(ratios, codes, axis=1)
    return (weights * samples).sum(1) / weights.sum(1)


def restore(samples, edges, coarse, centers):
    """Use observed centers where the quantile grid has no mass."""
    codes = np.searchsorted(edges, samples)
    flat = codes + np.arange(len(samples))[:, None] * coarse.shape[1]
    count = np.bincount(flat.ravel(), minlength=coarse.size).reshape(coarse.shape)
    totals = np.bincount(flat.ravel(), weights=samples.ravel(), minlength=coarse.size).reshape(
        coarse.shape
    )
    means = (totals + centers) / (count + 1)
    return (means * coarse).sum(axis=1)


def estimate(run, x, cats, cache, *, refined=False):
    from causilo import CausiloClassifier, CausiloRegressor

    from .codebook import quantize
    from .support import ordering

    raw = x.to_numpy(float)
    info = {}
    arms = {"base": 0.0, "weak": 0.25, "half": 0.5, "full": 1.0}
    if refined:
        arms = {"base": 0.0, "half": 0.5, "restored": 0.5, "strong": 0.75}
    centers = {}
    outputs = {k: raw.copy() for k in arms}
    jobs = [{}, {}]
    query = [{}, {}]
    grid = ((np.arange(127) + 0.5) / 127).tolist()
    for j, c in enumerate(x):
        missing = x[c].isna().to_numpy()
        if not missing.any():
            continue
        obs = raw[~missing, j]
        levels, codes = np.unique(obs, return_inverse=True)
        if len(levels) == 1:
            for out in outputs.values():
                out[missing, j] = levels[0]
            continue
        z = x.drop(columns=c)
        a, b = z.loc[~missing], z.loc[missing]
        continuous = j not in cats and len(levels) > 10
        jobs[int(continuous)][c] = (a, pd.Series(obs if continuous else codes, index=a.index))
        query[int(continuous)][c] = (
            dict(X=b, output_type="quantiles", quantiles=grid) if continuous else b
        )
        support = None
        if continuous:
            centers[c], group = quantize(obs, limit=10 if refined else 5)
            if group.max() > 0:
                # Quantization partitions contiguous levels, possibly with ties.
                membership = group[np.argsort(obs)]
                ordered = np.sort(obs)
                indices = np.flatnonzero(np.diff(membership))
                support = (ordered[indices] + ordered[indices + 1]) / 2
        elif len(levels) > 2:
            idx = ordering(a, codes, len(levels)) if j in cats else np.arange(len(levels))
            k = min(5, (len(levels) + 1) // 2)
            mapping = (idx * k) // len(levels)
            support = np.eye(k)[mapping]
            group = mapping[codes]
        if support is not None:
            key = "coarse_" + c
            jobs[0][key] = (a, pd.Series(group, index=a.index))
            query[0][key] = b
        info[c] = (j, missing, levels, continuous, support)
    predictions = {}
    for i, (kind, cls) in enumerate(
        [("classification", CausiloClassifier), ("regression", CausiloRegressor)]
    ):
        if not jobs[i]:
            continue
        options = run.backend(kind).model_options
        if kind not in cache:
            cache[kind] = cls(**options)
        estimator = cache[kind]
        start = time.perf_counter()
        estimator.fit_batched(jobs[i])
        run.fit += time.perf_counter() - start
        if i:
            predictions.update(estimator.predict_batched(query[i]))
        else:
            for key, p in estimator.predict_proba_batched(query[i]).items():
                predictions[key] = p[:, np.argsort(estimator.classes_batched_[key])]
    for c, (j, missing, levels, continuous, support) in info.items():
        for name, w in arms.items():
            fine = predictions[c]
            coarse = predictions.get("coarse_" + c)
            if continuous:
                fine = fine.clip(levels.min(), levels.max())
                if refined and name in ("restored", "strong") and support is not None:
                    value = (1 - w) * fine.mean(1) + w * restore(fine, support, coarse, centers[c])
                else:
                    value = integrate(fine, support, coarse, w) if support is not None else fine.mean(1)
            else:
                if refined and name in ("restored", "strong") and support is not None:
                    p = (1 - w) * fine + w * tilt(fine, support, coarse, 1.0)
                else:
                    p = tilt(fine, support, coarse, w) if support is not None else fine
                value = levels[p.argmax(1)] if j in cats else p @ levels
            outputs[name][missing, j] = value
    return outputs
