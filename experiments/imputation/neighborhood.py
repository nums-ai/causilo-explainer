"""Fast sparse-neighbor aggregation and bounded shallow trees."""

import time

import numpy as np
import pandas as pd

from .conditional import associations, moments, numeric


def neighbors(a, b, device):
    import torch

    # Only use shared observed positions. Every reconstructed coordinate
    # is missing in the row whose similarity weights it uses.
    def convert(v):
        x = torch.as_tensor(v, dtype=torch.float32, device=device)
        return x.nan_to_num(), x.isfinite().float()

    x, m = convert(a)
    q, r = convert(b)
    match = q @ x.T
    union = (q @ m.T + r @ x.T - match).clamp_min(1.0)
    similarity = match / union
    priors = x.sum(0) / m.sum(0).clamp_min(1.0)
    outputs = {}
    for k in (3, 16, 64):
        value, idx = similarity.topk(min(k, len(a)))
        weights = torch.zeros_like(similarity).scatter_(1, idx, value**4)
        count = weights @ m
        mean = torch.where(count > 1.0e-7, (weights @ x) / count.clamp_min(1.0e-7), priors)
        outputs[str(k)] = mean.cpu().numpy()
    return outputs


def sparse(x, q, device, limit):
    from .conditional import binary

    levels = [x[c].value_counts().index for c in x]
    v = np.stack(
        [
            lev.get_indexer(pd.concat([x[c], q[c]], ignore_index=True))
            for c, lev in zip(x, levels, strict=True)
        ],
        axis=1,
    ).astype(float)
    v[v < 0] = np.nan
    a, b = v[: len(x)], v[len(x) :]
    scores = neighbors(a, b, device)
    p, steps = binary(a, b, device, limit)
    frames = {}
    for name, prob in (
        ("neighbors", scores["16"]),
        ("local", 0.75 * p + 0.25 * scores["16"]),
        ("balanced", 0.65 * p + 0.35 * scores["3"]),
    ):
        arr = q.to_numpy(copy=True)
        for j, lev in enumerate(levels):
            ok = np.isnan(b[:, j]) & q.iloc[:, j].isna().to_numpy()
            arr[ok, j] = lev.to_numpy()[(prob[ok, j] > (0.4 if name == "balanced" else 0.5)).astype(int)]
        frames[name] = pd.DataFrame(arr, index=q.index, columns=q.columns)
    return frames, steps


def small_trees(x, q, limit, *, sparse_fallback=False):
    from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor

    cats = x.select_dtypes(exclude="number").columns
    nums = x.select_dtypes(include="number").columns
    out = q.copy()
    if len(cats):
        out[cats] = associations(x[cats], q[cats], limit)
    if len(nums):
        out[nums] = numeric(x[nums].to_numpy(float), q[nums].to_numpy(float))
    n = len(x)
    codes = []
    levels = {}
    for c in x:
        if c in cats:
            levels[c] = x[c].value_counts().index
            encoded = levels[c].get_indexer(pd.concat([x[c], q[c]], ignore_index=True)).astype(float)
            encoded[encoded < 0] = np.nan
        else:
            encoded = np.concatenate([x[c], q[c]]).astype(float)
        codes.append(encoded)
    v = np.column_stack(codes)
    train = v[:n]
    # Combine linear association, nonlinear rank association, and mask association.
    corr, _, _, count = moments(train)
    ranks = pd.DataFrame(train).rank(pct=True).to_numpy()
    rank_corr = moments(ranks)[0]
    gap = moments(np.column_stack([ranks, np.isnan(train).astype(float)]))[0][
        : len(x.columns), len(x.columns) :
    ]
    strength = np.maximum(
        np.maximum(abs(corr), abs(rank_corr)) * np.sqrt(count / (count + 60)), abs(gap)
    )
    np.fill_diagonal(strength, -np.inf)
    filled = np.where(np.isfinite(v), v, np.nanmedian(train, axis=0))
    rng = np.random.default_rng(42)
    calls = 0
    for j, c in enumerate(x):
        if time.perf_counter() > limit:
            break
        cls = c in cats
        if cls and len(levels[c]) > 64:
            continue
        rows = np.flatnonzero(np.isfinite(train[:, j]))
        test = np.flatnonzero(q[c].isna().to_numpy())
        if len(rows) < 32 or not len(test):
            continue
        if sparse_fallback and not cls and len(rows) < 0.20 * n:
            out.iloc[test, j] = np.nanmedian(train[:, j])
            continue
        if sparse_fallback is True and cls:
            if len(rows) > 8192:
                rows = rng.choice(rows, size=8192, replace=False)
        elif len(rows) > 4096:
            rows = rng.choice(rows, size=4096, replace=False)
        y = train[rows, j]
        if np.ptp(y) == 0:
            continue
        cols = np.argsort(-strength[j])[: min(20, len(codes) - 1)]

        if cls and sparse_fallback in (True, "extended"):
            # Include all other categorical sources, retaining the numerical shortlist.
            cols = np.union1d(cols, [i for i, c2 in enumerate(x) if c2 in cats and i != j]).astype(int)

        def inputs(idx):
            return np.column_stack([filled[np.ix_(idx, cols)], np.isnan(v[np.ix_(idx, cols)])])

        cls_model = ExtraTreesClassifier if cls else ExtraTreesRegressor
        model = cls_model(n_estimators=12, max_depth=14, random_state=42, max_features=0.65, n_jobs=1)
        if cls and sparse_fallback is True:
            model.set_params(n_estimators=24, max_features=0.4, class_weight="balanced", max_depth=20)
        if cls and sparse_fallback == "extended":
            model.set_params(n_estimators=18, max_features=0.5, max_depth=22, n_jobs=3)
        model.fit(inputs(rows), y)
        calls += 1
        if cls:
            probs = model.predict_proba(inputs(test + n))
            values = levels[c].take(model.classes_[probs.argmax(1)].astype(int)).to_numpy()
            use = probs.max(1) >= (0.25 if sparse_fallback == "extended" else 0.6)
            if sparse_fallback is True:
                use = probs.max(1) >= 0.7
            out.iloc[test[use], j] = values[use]
        else:
            out.iloc[test, j] = model.predict(inputs(test + n))
    return {"trees": out}, calls


def solve(x, q, device, deadline):
    limit = time.perf_counter() + deadline
    if not len(x.select_dtypes(include="number").columns) and all(x[c].nunique() == 2 for c in x):
        frames, count = sparse(x, q, device, limit)
    else:
        frames, count = small_trees(x, q, limit)
    for out in frames.values():
        if out.isna().any().any():
            raise ValueError("Incomplete predictions")
        keep = q.notna().to_numpy()
        np.testing.assert_array_equal(out.to_numpy()[keep], q.to_numpy()[keep])
    return frames, count
