"""Bounded ridge projections for observed training targets and innovation prediction."""

import numpy as np
import pandas as pd


def design(x, q, limit=128):
    """Training percentiles, magnitudes, discrete levels and absence flags."""
    blocks = []
    rng = np.random.default_rng(14)
    cols = np.sort(rng.choice(x.shape[1], min(x.shape[1], 64), replace=False))
    for j in cols:
        c = x.columns[j]
        a = x[c].dropna()
        if a.empty:
            continue
        v = pd.concat([x[c], q[c]], ignore_index=True)
        if pd.api.types.is_numeric_dtype(a) and a.nunique() > 8:
            s = np.sort(a.to_numpy(float))
            z = v.to_numpy(float)
            rank = (np.searchsorted(s, z, "left") + np.searchsorted(s, z, "right")) / len(s) - 1
            standard = np.clip((z - s.mean()) / (s.std() + 1e-9), -5, 5)
            block = np.stack([rank, standard, np.abs(rank)], axis=1)
            block[~np.isfinite(z)] = 0
        else:
            levels = a.value_counts().index[:12]
            block = (levels.get_indexer(v)[:, None] == np.arange(len(levels))).astype(float)
        blocks.extend([block, v.isna().to_numpy(float)[:, None]])
    if not blocks:
        return np.ones((len(x) + len(q), 1))
    a = np.hstack(blocks)
    center = a[: len(x)].mean(0)
    a = (a - center) / np.maximum(a[: len(x)].std(0), 0.25)
    if a.shape[1] > limit:
        a = a @ rng.normal(size=(a.shape[1], limit)) / np.sqrt(a.shape[1])
    return np.column_stack([np.ones(len(a)), a])


def leave_one_out(z, y, alpha):
    """Exact fixed-design leave-one-out ridge, with a target-independent penalty."""
    n = len(y)
    a = z[:n]
    kernel = a.T @ a + alpha * np.eye(a.shape[1])
    projection = np.linalg.solve(kernel, a.T).T
    fitted = z @ (projection.T @ y)
    leverage = (projection * a).sum(axis=1, keepdims=True)
    fitted[:n] = (fitted[:n] - leverage * y) / np.maximum(1 - leverage, 1e-8)
    return fitted


def innovations(run, x, cats, models):
    import time

    from causilo import CausiloClassifier, CausiloRegressor

    out = x.to_numpy(float, copy=True)
    for task, cls in [("classification", CausiloClassifier), ("regression", CausiloRegressor)]:
        train, query, info = {}, {}, {}
        for j, c in enumerate(x):
            miss = x[c].isna().to_numpy()
            if not miss.any():
                continue
            y = x.loc[~miss, c].to_numpy(float)
            levels, code = np.unique(y, return_inverse=True)
            if len(levels) == 1:
                out[miss, j] = levels[0]
                continue
            discrete = j in cats or len(levels) <= 10
            if discrete != (task == "classification"):
                continue
            a = x.loc[~miss].drop(columns=c)
            b = x.loc[miss].drop(columns=c)
            z = design(a, b)
            target = np.eye(len(levels))[code] if discrete else y[:, None]
            pred = leave_one_out(z, target, max(10, len(y) * 0.025))
            if discrete:
                common = np.argsort(-np.bincount(code))[:4]
                response = code
            else:
                common = [0]
                response = y - pred[: len(y), 0]
            for i in common:
                a[f"linear_{i}"] = pred[: len(y), i]
                b[f"linear_{i}"] = pred[len(y) :, i]
            train[c] = (a, pd.Series(response, index=a.index))
            query[c] = b
            info[c] = (j, miss, levels, pred[len(y) :, 0])
        if not train:
            continue
        start = time.perf_counter()
        opts = run.backend(task).model_options
        opts["n_estimators"] = 2
        if task not in models:
            models[task] = cls(**opts)
        model = models[task]
        model.fit_batched(train)
        run.fit += time.perf_counter() - start
        outputs = (
            model.predict_proba_batched(query)
            if task == "classification"
            else model.predict_batched(query)
        )
        for c, v in outputs.items():
            j, miss, levels, offset = info[c]
            if task == "classification":
                labels = levels[np.asarray(model.classes_batched_[c], int)]
                result = labels[v.argmax(axis=1)] if j in cats else v @ labels
            else:
                result = np.clip(v + offset, levels.min(), levels.max())
            out[miss, j] = result
    return out


def adjust(run, x, q, y, metric, ref):
    """Estimate local error from a held-out, mask-matched training subset."""
    from sklearn.model_selection import train_test_split

    from .batch_policy import resample
    from .specialist import predict

    reg = metric == "rmse"
    fit, val = train_test_split(
        np.arange(len(y)), random_state=42, test_size=0.3, stratify=None if reg else y
    )
    fit, val = fit[:1536], val[:768]
    if not reg and y.iloc[fit].nunique() != y.nunique():
        return np.zeros_like(ref)
    a = x.iloc[fit]
    b = resample(x.iloc[val], q.isna().to_numpy(), 42, True)
    p, _ = predict(run, a, b, y.iloc[fit], metric, adapt=False)
    if reg:
        err = (y.iloc[val].to_numpy() - p)[:, None]
    else:
        err = (y.iloc[val].to_numpy()[:, None] == np.asarray(sorted(y.unique()))).astype(float) - p
    z = design(b, q, limit=72)
    scores = np.concatenate([p, ref])
    if reg:
        scores = (scores[:, None] - y.mean()) / (y.std() + 1e-8)
    z = np.column_stack([z, 2 * scores, 2 * basis(scores)])
    pred = leave_one_out(z, err, len(val) * 0.6)
    correction = pred[len(val) :]
    if reg:
        return correction[:, 0]
    return correction


def basis(scores):
    return np.abs(scores - 0.5)


def corrected(ref, delta, w):
    if ref.ndim == 1:
        return ref + w * delta
    p = ref * np.exp(np.clip(w * delta / np.maximum(0.05, ref), -1, 1))
    return p / p.sum(1, keepdims=True)
