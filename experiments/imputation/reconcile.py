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


def estimate(
    run,
    x,
    cats,
    cache,
    *,
    refined=False,
    samples=None,
    coarse_outputs=None,
    rare=None,
    cuts=None,
    heads=None,
    differences=False,
    lift=False,
):
    from causilo import CausiloClassifier, CausiloRegressor

    from .codebook import quantize
    from .support import ordering

    raw = x.to_numpy(float)
    info = {}
    arms = {"base": 0.0, "weak": 0.25, "half": 0.5, "full": 1.0}
    if refined:
        arms = {"base": 0.0, "half": 0.5, "restored": 0.5, "strong": 0.75}
    if samples is not None:
        arms = {"base": 0.0, "half": 0.5}
    centers = {}
    outputs = {k: raw.copy() for k in arms}
    jobs = [{}, {}]
    query = [{}, {}]
    size = 63 if samples is not None else 127
    priorities = {}
    grid = ((np.arange(size) + 0.5) / size).tolist()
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
        if differences:
            from .large_boost import enrich

            a, b = enrich(a, b)
        if lift:
            from .joint_lift import transform as add_lift

            a, b = add_lift(a, b)
        continuous = j not in cats and len(levels) > 10
        jobs[int(continuous)][c] = (a, pd.Series(obs if continuous else codes, index=a.index))
        query[int(continuous)][c] = (
            dict(X=b, output_type="quantiles", quantiles=grid) if continuous else b
        )
        support = None
        if continuous:
            if rare is not None:
                from .allocation import rare_edges

                edges = rare_edges(obs)
                if edges is not None:
                    key = "rare_" + c
                    jobs[0][key] = (a, pd.Series(np.searchsorted(edges, obs), index=a.index))
                    query[0][key] = b
                    rare[j] = edges, key
                    sq = (np.sort(obs) - obs.mean()) ** 2
                    n = len(obs) // 20
                    priorities[j] = max(sq[:n].sum(), sq[-n:].sum()) / sq.sum()
            centers[c], group = quantize(obs, limit=10 if refined else 5)
            if group.max() > 0:
                # Quantization partitions contiguous levels, possibly with ties.
                membership = group[np.argsort(obs)]
                ordered = np.sort(obs)
                indices = np.flatnonzero(np.diff(membership))
                support = (ordered[indices] + ordered[indices + 1]) / 2
        elif len(levels) > 2 and samples is None:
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
    if cuts is not None:
        for j, levels in thresholds(x, cats).items():
            c = x.columns[j]
            a, y = jobs[0][c]
            keys = []
            for t in range(len(levels) - 1):
                key = f"ordinal_{t}_{c}"
                jobs[0][key] = a, (y > t).astype(int)
                query[0][key] = query[0][c]
                keys.append(key)
            cuts[j] = levels, keys
    if len(priorities) > 4:
        cutoff = sorted(priorities.values(), reverse=True)[4]
        for j, value in priorities.items():
            if value <= cutoff:
                _, key = rare.pop(j)
                del jobs[0][key], query[0][key]
    if heads is not None:
        from .probit import request_heads

        heads.update(request_heads(x, cats, jobs, query, grid))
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
    if heads is not None:
        from .probit import decode

        for j, (key, use, spec) in heads.items():
            heads[j] = use, decode(predictions[key], *spec)
    if cuts is not None:
        for j, (levels, keys) in cuts.items():
            cuts[j] = levels, np.column_stack([predictions[key][:, 1] for key in keys])
    if rare is not None:
        for j, (edges, key) in rare.items():
            rare[j] = edges, predictions[key]
    for c, (j, missing, levels, continuous, support) in info.items():
        if samples is not None:
            samples[j] = predictions[c]
            if continuous and support is not None and coarse_outputs is not None:
                coarse_outputs[j] = support, predictions["coarse_" + c]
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


def bucket_means(dist, levels, edges, coarse, strengths):
    """Transport TabSil bucket mass to a Causilo partition in original units."""
    mid = ((dist.borders[:-1] + dist.borders[1:]) / 2).clip(levels[0], levels[-1])
    p = np.exp(dist.log_probs)
    codes = np.searchsorted(edges, mid)
    bins = np.eye(coarse.shape[1])[codes]
    mass = p @ bins
    moment = p @ (bins * mid[:, None])
    ratio = ((coarse + 1e-4) / (mass + 1e-4)).clip(0.1, 10)
    result = {}
    for name, power in strengths.items():
        w = ratio**power
        result[name] = (moment * w).sum(1) / (mass * w).sum(1)
    return result


def cross(run, x, cats, cache):
    """Use one classifier batch for all discrete and coarsened numerical targets."""
    from causilo import CausiloClassifier

    from .codebook import quantize
    from .companion import impute, pool

    distributions = {}
    peer = impute(run, x, cats, distributions=distributions)
    arms = {"base": 0, "weak": 0.25, "half": 0.5, "strong": 0.75}
    raw = x.to_numpy(float)
    outputs = {k: raw.copy() for k in arms}
    jobs, queries, info = {}, {}, {}
    for j, c in enumerate(x):
        missing = np.isnan(raw[:, j])
        if not missing.any():
            continue
        obs = raw[~missing, j]
        levels, codes = np.unique(obs, return_inverse=True)
        edges = None
        if j in distributions:
            _, codes = quantize(obs, limit=5)
            ix = np.argsort(obs)
            split = np.flatnonzero(np.diff(codes[ix]))
            edges = (obs[ix[split]] + obs[ix[split + 1]]) / 2
        if codes.max() == 0:
            for out in outputs.values():
                out[missing, j] = peer[j] if edges is not None else levels[0]
            continue
        z = x.drop(columns=c)
        a = z.loc[~missing]
        jobs[c] = a, pd.Series(codes, index=a.index)
        queries[c] = z.loc[missing]
        info[c] = j, missing, levels, edges
    if not jobs:
        return outputs
    opts = run.backend("classification").model_options
    if "classification" not in cache:
        cache["classification"] = CausiloClassifier(**opts)
    clf = cache["classification"]
    start = time.perf_counter()
    clf.fit_batched(jobs)
    run.fit += time.perf_counter() - start
    for c, scores in clf.predict_proba_batched(queries).items():
        j, missing, levels, edges = info[c]
        p = scores[:, np.argsort(clf.classes_batched_[c])]
        if edges is None:
            combined = pool(p, peer[j], "geometric")
            combined /= combined.sum(1, keepdims=True)
            value = levels[combined.argmax(1)] if j in cats else combined @ levels
            for out in outputs.values():
                out[missing, j] = value
        else:
            means = bucket_means(distributions[j], levels, edges, p, arms)
            for name, out in outputs.items():
                out[missing, j] = means[name]
    return outputs


def thresholds(x, cats):
    """Use all supported splits or none. Limit auxiliary heads per table."""
    result = {}
    for j, c in enumerate(x):
        if j in cats or not x[c].hasnans:
            continue
        levels, counts = np.unique(x[c].dropna(), return_counts=True)
        if 3 <= len(levels) <= 10 and min(counts[0], counts[-1]) >= 8:
            result[j] = levels
    return result if sum(len(v) - 1 for v in result.values()) <= 12 else {}


def ordinal_mean(levels, exceed):
    """Integrate estimated tail probabilities on the original, uneven support."""
    return levels[0] + exceed @ np.diff(levels)
