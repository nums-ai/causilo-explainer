"""Train a small output correction on pseudo-gaps from each target's observed rows."""

import time

import numpy as np
import pandas as pd


def correction(features, errors, n, penalty=80):
    design = np.column_stack([np.ones(len(features)), features])
    x = design[:n]
    weights = np.linalg.solve(x.T @ x + penalty * np.eye(x.shape[1]), x.T @ errors)
    return design[n:] @ weights


def regress(samples, truth, train):
    n = len(truth)
    mean, scale = train.mean(), max(train.std(), 1e-10)
    values = samples.clip(train.min(), train.max())
    pred = values.mean(axis=1)
    center = (pred - mean) / scale
    spread = (values[:, -9] - values[:, 8]) / scale
    skew = (pred - values[:, values.shape[1] // 2]) / scale
    features = np.column_stack([center, spread - 1, center * spread, 4 * skew]).clip(-3, 3)
    residual = ((truth - pred[:n]) / scale).clip(-3, 3)
    return pred[n:], scale * correction(features, residual, n).clip(-0.25, 0.25)


def classify(p, codes):
    n = len(codes)
    err = np.eye(p.shape[1])[codes] - p[:n]
    features = np.column_stack([p, (p * p).sum(axis=1)])
    adjustment = correction(features, err, n)
    return p[n:], adjustment


def estimate(run, x, cats, cache):
    from causilo import CausiloClassifier, CausiloRegressor

    table = x.to_numpy(float)
    outputs = {k: table.copy() for k in ("raw", "half", "adjusted", "reverse")}
    grid = ((np.arange(63) + 0.5) / 63).tolist()
    for disc, task, cls in [
        (True, "classification", CausiloClassifier),
        (False, "regression", CausiloRegressor),
    ]:
        contexts, queries, info = {}, {}, {}

        def add(key, a, b, y):
            contexts[key] = (a, pd.Series(y, index=a.index))
            queries[key] = b if disc else dict(X=b, output_type="quantiles", quantiles=grid)

        for j, c in enumerate(x):
            missing = x[c].isna().to_numpy()
            if not missing.any():
                continue
            values = table[~missing, j]
            levels, inverse = np.unique(values, return_inverse=True)
            if disc != (j in cats or len(levels) <= 10):
                continue
            if len(levels) == 1:
                for out in outputs.values():
                    out[missing, j] = levels[0]
                continue
            targets = inverse if disc else values
            # Always drop the target before forming either context.
            z = x.drop(columns=c)
            a, b = z.loc[~missing], z.loc[missing]
            valid = np.random.default_rng(701).permutation(len(a)) % 4 == 0
            add(c, a, b, targets)
            add("aux_" + c, a.iloc[~valid], a.iloc[valid], targets[~valid])
            info[c] = (j, missing, levels, targets[valid], targets[~valid])
        if not contexts:
            continue
        opts = run.backend(task).model_options
        if task not in cache:
            cache[task] = cls(**opts)
        model = cache[task]
        start = time.perf_counter()
        model.fit_batched(contexts)
        run.fit += time.perf_counter() - start
        preds = model.predict_proba_batched(queries) if disc else model.predict_batched(queries)
        for c, (j, missing, levels, truth, train) in info.items():
            blocks = []
            for key in ("aux_" + c, c):
                block = preds[key]
                if disc:
                    aligned = np.zeros((len(block), len(levels)))
                    aligned[:, np.asarray(model.classes_batched_[key], int)] = block
                    block = aligned
                blocks.append(block)
            stacked = np.vstack(blocks)
            if disc:
                base, delta = classify(stacked, truth)
            else:
                base, delta = regress(stacked, truth, train)
                base = blocks[1].clip(levels.min(), levels.max()).mean(axis=1)
            for k, w in [("raw", 0), ("half", 0.5), ("adjusted", 1), ("reverse", -0.5)]:
                p = base + w * delta
                if disc:
                    p = p.clip(min=1e-9)
                    p /= p.sum(axis=1, keepdims=True)
                    p = levels[p.argmax(axis=1)] if j in cats else p @ levels
                outputs[k][missing, j] = p.clip(levels.min(), levels.max())
    return outputs
