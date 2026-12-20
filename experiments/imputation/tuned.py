"""Proximal sparse classification and a fixed number of shared TFM batches."""

import time

import numpy as np
import pandas as pd

from .compact import refine
from .neighborhood import small_trees


def sparse(x, q, device, stop, *, grid=None, exclude=None):
    import torch

    vocab = [x[c].value_counts().index for c in x]
    a = np.stack(
        [
            lev.get_indexer(pd.concat([x[c], q[c]], ignore_index=True))
            for c, lev in zip(x, vocab, strict=True)
        ],
        axis=1,
    )
    data = torch.as_tensor(a, dtype=torch.float32, device=device)
    y = data[: len(x)].clamp_min(0)
    valid = data[: len(x)] >= 0
    prior = y.sum(0) / valid.sum(0)
    d = len(vocab)
    out = {}
    for name, lam, alpha in grid or [
        ("sparse", 0.0008, 0.35),
        ("weak", 0.00025, 0.35),
        ("elastic", 0.00012, 0.5),
    ]:
        if out and time.perf_counter() > stop:
            break
        scale = (prior * (1 - prior)).clamp_min(0.001) ** alpha
        features = ((data - prior) / scale).masked_fill(data < 0, 0)
        if exclude is not None:
            # Only remove input channels. Keep all observed training responses.
            features[:, torch.as_tensor(exclude, device=device)] = 0
        z = features[: len(x)]
        # Nesterov acceleration with elementwise soft thresholding.
        w = torch.zeros((d, d), device=device)
        u = w
        intercept = prior.logit()
        bias = intercept
        step = 3.8 / (torch.linalg.matrix_norm(z.T @ z / len(x), ord=2) + 1)
        for i in range(900):
            if i % 50 == 0 and time.perf_counter() > stop:
                break
            diff = ((z @ u + bias).sigmoid() - y) * valid
            grad = z.T @ diff / len(x)
            v = u - step * (grad + 0.0002 * u)
            next_w = (v.sign() * (v.abs() - lam * step).clamp_min(0)).fill_diagonal_(0)
            next_b = bias - step * diff.mean(0)
            momentum = i / (i + 3)
            u = next_w + momentum * (next_w - w)
            bias = next_b + momentum * (next_b - intercept)
            w, intercept = next_w, next_b
        if grid is not None:
            return features, w, intercept, valid, y, vocab
        scores = (features[len(x) :] @ w + intercept).sigmoid().cpu().numpy()
        result = q.to_numpy(copy=True)
        for j, lev in enumerate(vocab):
            use = q.iloc[:, j].isna().to_numpy()
            result[use, j] = lev.to_numpy()[(scores[use, j] > 0.5).astype(int)]
        out[name] = pd.DataFrame(result, index=q.index, columns=q.columns)
    return out, dict(tfm_targets=0)


def categories(run, x, q, base, stop, *, adjust=False):
    from causilo import CausiloClassifier

    if time.perf_counter() > stop:
        return base, 0
    train, query, levels, rows = {}, {}, {}, {}
    rng = np.random.default_rng(42)
    # Keep the categorical inputs and the most frequently observed numeric predictors.
    nominal = list(x.select_dtypes(exclude="number").columns)
    dense = list(x.select_dtypes(include="number").notna().mean().nlargest(32).index)
    for c in nominal:
        if not 2 <= x[c].nunique() <= 10:
            continue
        ix = np.flatnonzero(x[c].notna().to_numpy())
        miss = np.flatnonzero(q[c].isna().to_numpy())[:2048]
        if not len(miss):
            continue
        if adjust and len(ix) > 2048:
            ix = rng.choice(ix, 2048, replace=False)
        elif len(ix) > 3072:
            ix = rng.choice(ix, 3072, replace=False)
        codes, unique = pd.factorize(x.iloc[ix][c], sort=True)
        if len(unique) < 2:
            continue
        cols = [s for s in nominal + dense if s != c]
        train[c] = (x.iloc[ix][cols], pd.Series(codes, index=x.index[ix]))
        query[c] = q.iloc[miss][cols]
        levels[c] = unique
        rows[c] = miss
        if len(train) >= 20:
            break
    if not train:
        return base, 0
    model = CausiloClassifier(**run.backend("classification").model_options)
    begin = time.perf_counter()
    model.fit_batched(train)
    run.fit += time.perf_counter() - begin
    out = base.copy()
    for c, p in model.predict_proba_batched(query).items():
        if adjust:
            prior = x[c].value_counts(normalize=True).reindex(levels[c]).to_numpy()
            p = p / np.maximum(prior, 0.001) ** 0.35
            p = p / p.sum(1, keepdims=True)
        ix = p.max(1) > (0.42 if adjust else 0.55)
        out.iloc[rows[c][ix], out.columns.get_loc(c)] = levels[c].take(p[ix].argmax(1)).to_numpy()
    return out, len(train)


def solve(run, x, q, device, start):
    if all(x[c].nunique() == 2 for c in x):
        frames, info = sparse(x, q, device, start + 35)
    else:
        initial, count = small_trees(x, q, start + 16, sparse_fallback="median")
        base = initial["trees"]
        elapsed = time.perf_counter() - start
        out, n, cells = refine(
            run, x, q, base, start + 47, share=True, max_targets=128, max_features=48, max_queries=512
        )
        category, ncat = categories(run, x, q, out, start + 54)
        frames = {"regression": out, "tuned": category}
        info = dict(
            trees=count, tfm_targets=n, class_targets=ncat, tfm_queries=cells, base_seconds=elapsed
        )
    for frame in frames.values():
        if frame.isna().any().any():
            raise ValueError("Incomplete reconstruction")
        keep = q.notna().to_numpy()
        np.testing.assert_array_equal(frame.to_numpy()[keep], q.to_numpy()[keep])
    return frames, info
