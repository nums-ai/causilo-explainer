"""Estimate local probability errors in frozen query representations."""

import os
import time

import numpy as np


def partition(y):
    # Keep a support example of every class. All calibration labels
    # are excluded from the transformer's context.
    rows = np.random.default_rng(773).permutation(len(y))
    _, first = np.unique(y[rows], return_index=True)
    eligible = np.delete(rows, first)
    calibration = eligible[: min(len(rows) // 3, 768)]
    return np.setdiff1d(rows, calibration), calibration


def correct(representations, probabilities, held_labels):
    import torch

    n = len(held_labels)
    x = representations.float()
    if x.ndim != 3 or x.shape[1] != len(probabilities) or not 1 < n < len(probabilities):
        raise ValueError("Unaligned calibration")
    z = torch.nn.functional.normalize(x - x[:, :n].mean(1, keepdim=True), dim=2)
    kernel = (z @ z[:, :n].transpose(1, 2)).mean(0)
    kernel = 0.5 * kernel + 0.5 * kernel.square() + 0.05
    p = torch.as_tensor(probabilities, dtype=x.dtype, device=x.device)
    y = torch.as_tensor(held_labels, dtype=torch.long, device=x.device)
    error = torch.nn.functional.one_hot(y, num_classes=p.shape[1]) - p[:n]
    # Stabilize a first logistic residual step in low-probability classes.
    curvature = (p[:n] * (1 - p[:n])).mean(0).clamp_min(0.05)
    gram = kernel[:n] + 4 * torch.eye(n, device=x.device)
    adjustment = (kernel[n:] @ torch.linalg.solve(gram, error)) / curvature
    return adjustment.clamp(-1.5, 1.5).cpu().numpy().astype(float)


def adjust(base, delta, weight):
    score = np.log(base.clip(min=1e-15)) + weight * delta
    prob = np.exp(score - score.max(1, keepdims=True))
    return prob / prob.sum(1, keepdims=True)


def forecast(run, x, q, y, base):
    from tabsil import TabSilClassifier

    from .companion import arrays, weights

    if (
        not y.index.equals(x.index)
        or y.isna().any()
        or len(x) < 64
        or max(len(x), len(q)) > 8192
        or x.shape[1] > 64
    ):
        raise ValueError("Readout outside pilot scope")
    levels, codes = np.unique(y, return_inverse=True)
    if not 2 <= len(levels) <= 10 or base.shape != (len(q), len(levels)):
        raise ValueError("Unsupported labels")
    context, held = partition(codes)
    a, b, cats = arrays(x, q)
    model, _ = weights()
    start = time.perf_counter()
    est = TabSilClassifier(
        model,
        n_estimators=1,
        device=os.getenv("IMPUTE_DEVICE", "cuda"),
        random_state=73,
        categorical_features_indices=cats,
    )
    est.fit(a[context], codes[context])
    run.fit += time.perf_counter() - start
    query = np.concatenate((a[held], b))
    run.calls += 1
    probs = est.predict_proba(query)[:, np.argsort(est.classes_)].astype(float)
    probs /= probs.sum(1, keepdims=True)
    end = len(model.icl_layers)
    run.calls += 1
    rep = est.test_representations(query, [end // 2 - 1, end - 4, end - 1])[0]
    delta = correct(rep, probs, codes[held])
    split = probs[len(held) :]
    return dict(
        original=base,
        split=0.75 * base + 0.25 * split,
        calibrated=0.75 * base + 0.25 * adjust(split, delta, 0.5),
        light=adjust(base, delta, 0.15),
        strong=adjust(base, delta, 0.5),
    )


def downstream(run, x, q, y, metric):
    from .record_match import baseline

    base = baseline(run, x, q, y, metric)
    return forecast(run, x, q, y, base), dict(affected=len(q))


def reconstruct(run, x, cats, base, samples, peer):
    from .companion import pool

    outputs = {k: base.copy() for k in ("original", "split", "calibrated", "light", "strong")}
    choices = {}
    for j in cats:
        if j not in samples or j not in peer:
            continue
        p = pool(samples[j], peer[j], "geometric")
        if 2 <= p.shape[1] <= 10 and x.iloc[:, j].count() >= 64:
            choices[j] = p / p.sum(1, keepdims=True)
    selected = sorted(choices, key=lambda j: choices[j].max(1).mean())[:2]
    for j in selected:
        c = x.columns[j]
        a = x.drop(columns=c)
        observed = x[c].notna()
        y = x.loc[observed, c]
        for key, p in forecast(run, a[observed], a[~observed], y, choices[j]).items():
            if key != "original":
                outputs[key][~observed.to_numpy(), j] = np.unique(y)[p.argmax(1)]
    return outputs, dict(embedded=len(selected))
