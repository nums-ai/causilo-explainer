"""Bounded correction of high-uncertainty predictions with train-fitted contexts."""

import time

import numpy as np
import pandas as pd

from .compact import refine
from .conditional import moments
from .neighborhood import small_trees


def linear(a, b, device, stop):
    import torch
    from torch.nn import functional as F

    # An independent sparse classifier per column in one matrix.
    data = torch.as_tensor(a, device=device, dtype=torch.float32)
    query = torch.as_tensor(b, device=device, dtype=torch.float32)
    d = data.size(1)
    valid = data.isfinite()
    y = data.nan_to_num()
    mean = data.nanmean(0)
    bias = mean.logit().detach().requires_grad_()
    scale = (mean * (1 - mean)).sqrt().clamp_min(0.15)
    inputs = ((data - mean) / scale).nan_to_num()
    test = ((query - mean) / scale).nan_to_num()
    weights = torch.zeros((d, d), device=device, requires_grad=True)
    opt = torch.optim.Adam([weights, bias], lr=0.015)
    preds = []
    for i in range(500):
        if i % 25 == 0:
            if device == "cuda":
                torch.cuda.synchronize()
            if time.perf_counter() > stop:
                break
        logits = inputs @ weights + bias
        loss = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
        penalty = 0.0008 * (weights.abs() / scale).sum() + 0.0002 * weights.square().sum()
        objective = (loss * valid).sum() / len(data) + penalty
        opt.zero_grad(set_to_none=True)
        objective.backward()
        opt.step()
        with torch.no_grad():
            weights.fill_diagonal_(0)
            if i in (99, 249, 499):
                preds.append((test @ weights + bias).sigmoid())
    if not preds:
        raise TimeoutError("No linear checkpoint")
    return torch.stack(preds).mean(0).cpu().numpy()


def classify(run, x, q, device, stop):
    from causilo import CausiloClassifier

    levels = [x[c].value_counts().index for c in x]
    data = np.stack(
        [
            lev.get_indexer(pd.concat([x[c], q[c]], ignore_index=True))
            for c, lev in zip(x, levels, strict=True)
        ],
        axis=1,
    ).astype(float)
    data[data < 0] = np.nan
    a, b = data[: len(x)], data[len(x) :]
    p = linear(a, b, device, stop - 20)

    def decode(score):
        out = q.to_numpy(copy=True)
        for j, lev in enumerate(levels):
            rows = q.iloc[:, j].isna().to_numpy()
            out[rows, j] = lev.to_numpy()[(score[rows, j] > 0.5).astype(int)]
        return pd.DataFrame(out, index=q.index, columns=q.columns)

    initial = decode(p)
    base = time.perf_counter()
    corr = moments(a)[0]
    np.fill_diagonal(corr, np.nan)
    features = np.argsort(-np.abs(corr), axis=1)[:, : min(32, len(levels) - 1)]
    uncertainty = (np.minimum(p, 1 - p) * q.isna().to_numpy()).sum(0) / (
        1 + (np.nanmean(a, 0) * len(q) * 0.1)
    )
    chosen = np.argsort(-uncertainty)[:192]
    rng = np.random.default_rng(42)
    count, cells = 0, 0
    model = None
    for first in range(0, len(chosen), 48):
        if time.perf_counter() > stop:
            break
        contexts, queries, positions = {}, {}, {}
        for j in chosen[first : first + 48]:
            rows = np.flatnonzero(np.isfinite(a[:, j]))
            test = np.flatnonzero(q.iloc[:, j].isna().to_numpy())
            if not len(test):
                continue
            if len(rows) > 1024:
                rows = rng.choice(rows, 1024, replace=False)
            if len(np.unique(a[rows, j])) < 2:
                continue
            test = test[np.argsort(abs(p[test, j] - 0.5))[:192]]
            key = str(j)
            contexts[key] = (a[np.ix_(rows, features[j])], a[rows, j].astype(int))
            queries[key] = b[np.ix_(test, features[j])]
            positions[key] = test
        if not contexts:
            continue
        opts = run.backend("classification").model_options
        if model is None:
            model = CausiloClassifier(**opts)
        t = time.perf_counter()
        model.fit_batched(contexts)
        run.fit += time.perf_counter() - t
        for key, probs in model.predict_proba_batched(queries).items():
            p[positions[key], int(key)] = probs[:, 1]
            count += 1
            cells += len(probs)
    return {"linear": initial, "corrected": decode(p)}, dict(
        tfm_targets=count, tfm_queries=cells, refine_seconds=time.perf_counter() - base
    )


def solve(run, x, q, device, start):
    if all(x[c].nunique() == 2 for c in x):
        frames, info = classify(run, x, q, device, start + 43)
    else:
        base, trees = small_trees(x, q, start + 18, sparse_fallback=True)
        elapsed = time.perf_counter() - start
        out, n, cells = refine(
            run,
            x,
            q,
            base["trees"],
            start + 49,
            max_targets=128,
            max_rows=1024,
            max_features=64,
            max_queries=512,
        )
        frames = {"fallback": base["trees"], "mixed": out}
        info = dict(tfm_targets=n, tfm_queries=cells, base_seconds=elapsed, trees=trees)
    for out in frames.values():
        if out.isna().any().any():
            raise ValueError("Incomplete reconstruction")
        ok = q.notna().to_numpy()
        np.testing.assert_array_equal(out.to_numpy()[ok], q.to_numpy()[ok])
    return frames, info
