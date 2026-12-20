"""Cross-fitted summaries of univariate evidence for the current target."""

import numpy as np
import pandas as pd


def bins(x, q):
    ids = []
    offset = 0
    for c in x:
        a = x[c]
        if pd.api.types.is_numeric_dtype(a) and a.nunique() > 16:
            cuts = np.unique(np.nanquantile(a, np.arange(1, 16) / 16))
            both = np.concatenate([a.to_numpy(float), q[c].to_numpy(float)])
            code = np.where(np.isfinite(both), 1 + np.searchsorted(cuts, both), 0)
        else:
            levels = pd.Index(a.dropna().unique())
            both = np.concatenate([a.to_numpy(), q[c].to_numpy()])
            code = np.where(pd.isna(both), 0, 2 + levels.get_indexer(both))
        ids.append(code + offset)
        offset += int(code.max()) + 1
    return np.column_stack(ids), offset


def encode(x, q, y, classification, *, disjoint=False):
    if not x.columns.equals(q.columns) or not x.index.equals(y.index):
        raise ValueError("unaligned training context")
    if len(x) < 30 or not 0 < len(x.columns) <= 64 or len(x) > 16384:
        return x, q
    if classification:
        levels, codes = np.unique(y, return_inverse=True)
        if len(levels) > 10:
            return x, q
        labels = np.eye(len(levels))[codes, 1:]
    else:
        z = y.to_numpy(float)
        labels = np.stack([z, z * z], axis=1)
    codes, total = bins(x, q)
    n = len(x)
    folds = np.random.default_rng(73).permutation(n) % 3
    output = np.empty((len(codes), labels.shape[1] + 1))
    for fold in [0] if disjoint else range(4):
        train = folds == 0 if disjoint else folds != fold
        rows = (
            np.arange(len(codes))
            if disjoint
            else (np.flatnonzero(~train) if fold < 3 else np.arange(n, len(codes)))
        )
        flat = codes[:n][train].ravel()
        prior = labels[train].mean(0)
        count = np.bincount(flat, minlength=total)
        key = codes[rows]
        output[rows, -1] = (1 / np.sqrt(16 + count[key])).mean(1)
        for k, mu in enumerate(prior):
            sums = np.bincount(
                flat, weights=np.repeat(labels[train, k], codes.shape[1]), minlength=total
            )
            mean = (sums + 16 * mu) / (count + 16)
            output[rows, k] = mean[key].mean(1)
        if not classification:
            output[rows, 1] = np.sqrt(np.maximum(0, output[rows, 1] - output[rows, 0] ** 2))

    def append(frame, data):
        a = frame.copy()
        for i, col in enumerate(data.T):
            a.insert(len(a.columns), f"__evidence_{i}", col)
        return a

    return append(x, output[:n]), append(q, output[n:])


def split_context(x, q, y, classification, add):
    if len(x) < 90 or len(x) > 16384 or x.shape[1] > 64 or (classification and y.nunique() > 10):
        return x, q, y
    keep = np.random.default_rng(73).permutation(len(x)) % 3 != 0
    if classification and (
        y.iloc[keep].nunique() != y.nunique() or y.iloc[~keep].nunique() != y.nunique()
    ):
        return x, q, y
    if add:
        x, q = encode(x, q, y, classification, disjoint=True)
    return x.iloc[keep], q, y.iloc[keep]


def downstream(run, x, q, y, metric, v, *, disjoint=False):
    import time

    from .latent_down import reference
    from .rq2 import loss_metrics
    from .shortcut import route
    from .specialist import predict

    base = reference(run, x, q, y, metric)
    active = route(x.isna(), q.isna())[0] == "native"
    variants = {"router": loss_metrics(base, v, y, metric)}
    timing = {}
    for arm in ["control", "encoded"]:
        start = time.perf_counter()
        if active:
            if disjoint:
                a, b, u = split_context(x, q, y, metric != "rmse", arm == "encoded")
            else:
                a, b = encode(x, q, y, metric != "rmse") if arm == "encoded" else (x, q)
                u = y
            p = predict(run, a, b, u, metric, seed=91, adapt=False)[0]
        else:
            p = base
        timing[arm] = time.perf_counter() - start
        for k, w in [("light", 0.2), ("equal", 0.5), ("full", 1.0)]:
            variants[arm + "_" + k] = loss_metrics((1 - w) * base + w * p, v, y, metric)
    return dict(variants=variants, active=active, extra_seconds=timing)
