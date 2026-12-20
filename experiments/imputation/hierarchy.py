"""Bounded class trees for long vocabularies and point-mass numeric targets."""

import time

import numpy as np
import pandas as pd


def partitions(counts):
    """Keep common levels separate, then assign at most nine levels per child."""
    order = np.argsort(-counts, kind="stable")
    if len(order) <= 10:
        return [np.array([i]) for i in range(len(order))]
    if len(order) > 90:
        raise ValueError("Outside pilot class budget")
    singles = max(0, 10 - int(np.ceil((len(order) - 10) / 8)))
    return [np.array([i]) for i in order[:singles]] + list(np.array_split(order[singles:], 10 - singles))


def discrete_codes(v):
    levels, codes, counts = np.unique(v, return_inverse=True, return_counts=True)
    if len(levels) <= 10:
        return codes, levels
    mode = levels[counts.argmax()]
    if counts.max() < 0.75 * len(v):
        return None
    # Keep a point mass separate and subdivide nonmodal observations by rank.
    active = v != mode
    cuts = np.unique(np.quantile(v[active], np.arange(1, 9) / 9))
    raw = np.where(active, 1 + np.searchsorted(cuts, v), 0)
    _, ids = np.unique(raw, return_inverse=True)
    return ids, np.bincount(ids, weights=v) / np.bincount(ids)


def classifier_jobs(train, queries, target, a, b, codes, counts):
    groups = partitions(counts)
    mapping = np.empty(len(counts), int)
    for i, group in enumerate(groups):
        mapping[group] = i
        if len(group) == 1:
            continue
        rows = np.flatnonzero(np.isin(codes, group))
        key = f"{target}_leaf_{i}"
        lookup = np.empty(len(counts), int)
        lookup[group] = np.arange(len(group))
        train[key] = (a.iloc[rows], pd.Series(lookup[codes[rows]], index=a.index[rows]))
        queries[key] = b
    train[target] = (a, pd.Series(mapping[codes], index=a.index))
    queries[target] = b
    return groups


def reconstruct(run, x, cats, cache, *, tails=False):
    from causilo import CausiloClassifier, CausiloRegressor

    table = x.to_numpy(float)
    arms = ("inverse", "robust", "central") if tails else ("tree", "prior", "balanced")
    out = {k: table.copy() for k in arms}
    raw = {}
    jobs = [{}, {}]
    queries = [{}, {}]
    info = {}
    leaves = 0
    spikes = 0
    for j, c in enumerate(x):
        missing = x[c].isna().to_numpy()
        if not missing.any():
            continue
        values = table[~missing, j]
        levels, codes, counts = np.unique(values, return_inverse=True, return_counts=True)
        if len(levels) == 1:
            for arr in out.values():
                arr[missing, j] = levels[0]
            continue
        z = x.drop(columns=c)
        a, b = z.loc[~missing], z.loc[missing]
        if j in cats:
            groups = classifier_jobs(jobs[0], queries[0], c, a, b, codes, counts)
            leaves += sum(len(group) > 1 for group in groups)
            info[c] = (j, missing, levels, groups, counts)
        elif (encoded := discrete_codes(values)) is not None:
            ids, means = encoded
            jobs[0][c] = (a, pd.Series(ids, index=a.index))
            queries[0][c] = b
            info[c] = (j, missing, means, None, None)
            spikes += int(len(levels) > 10)
        else:
            if tails:
                from .tails import parameters

                center, scale, _ = parameters(values)
                raw[c] = values
                values = np.arcsinh((values - center) / scale)
            jobs[1][c] = (a, pd.Series(values, index=a.index))
            queries[1][c] = (
                dict(X=b, output_type="quantiles", quantiles=((np.arange(127) + 0.5) / 127).tolist())
                if tails
                else b
            )
            info[c] = (j, missing, levels, None, None)
    for i, (kind, cls) in enumerate(
        [("classification", CausiloClassifier), ("regression", CausiloRegressor)]
    ):
        if not jobs[i]:
            continue
        opts = run.backend(kind).model_options
        opts["n_estimators"] = 2 if tails else 4
        if kind not in cache:
            cache[kind] = cls(**opts)
        model = cache[kind]
        start = time.perf_counter()
        model.fit_batched(jobs[i])
        run.fit += time.perf_counter() - start
        if i == 1:
            for c, p in model.predict_batched(queries[i]).items():
                j, missing, levels, _, _ = info[c]
                if tails:
                    from .tails import integrate

                    mean, median, heavy = integrate(p, raw[c])
                    out["inverse"][missing, j] = mean
                    out["robust"][missing, j] = 0.75 * mean + 0.25 * median if heavy else mean
                    out["central"][missing, j] = median
                    continue
                for arr in out.values():
                    arr[missing, j] = p.clip(levels.min(), levels.max())
            continue
        probs = {
            k: v[:, np.argsort(model.classes_batched_[k])]
            for k, v in model.predict_proba_batched(queries[i]).items()
        }
        for c in jobs[i]:
            if c not in info:
                continue
            j, missing, levels, groups, counts = info[c]
            if groups is None:
                for arr in out.values():
                    arr[missing, j] = probs[c] @ levels
                continue
            p = np.zeros((missing.sum(), len(levels)))
            for k, group in enumerate(groups):
                leaf = 1 if len(group) == 1 else probs[f"{c}_leaf_{k}"]
                p[:, group] = probs[c][:, [k]] * leaf
            if not np.allclose(p.sum(1), 1, atol=1e-5):
                raise ValueError("Invalid marginal probabilities")
            if tails:
                for arr in out.values():
                    arr[missing, j] = levels[p.argmax(1)]
                continue
            prior = counts / counts.sum()
            for key, scores in [
                ("tree", p),
                ("prior", p * prior**0.12),
                ("balanced", p * (prior / (p.mean(0) + 1e-7)) ** 0.5),
            ]:
                out[key][missing, j] = levels[scores.argmax(1)]
    return out, dict(leaves=leaves, spikes=spikes)
