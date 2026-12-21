"""Constrain posterior mass when observed design cells are almost unique."""

import numpy as np
import pandas as pd


def sites(x, cats):
    """Detect repeated experimental units with an almost non-repeating factor."""
    result = {}
    for j, c in enumerate(x):
        if j in cats or not 11 <= x[c].nunique() <= 64 or not x[c].hasnans:
            continue
        observed = x[c].notna().to_numpy()
        levels, codes = np.unique(x.loc[observed, c], return_inverse=True)
        best = 0.0
        for i, key in enumerate(x):
            if i == j or not 3 <= x[key].nunique() <= len(x) / 3:
                continue
            anchors, labels = pd.factorize(x[key])
            index = anchors[observed]
            valid = index >= 0
            count = valid.sum()
            k = len(levels)
            density = count / (len(labels) * k)
            if count < max(100, 3 * len(labels)) or density < 0.08 or density <= best:
                continue
            pairs = np.bincount(index[valid] * k + codes[valid], minlength=len(labels) * k)
            if np.count_nonzero(pairs) < 0.96 * count:
                continue
            result[j] = levels, anchors[~observed], pairs.reshape(-1, k)
            best = density
    return result


def allocate(p, groups, counts):
    """Fit soft capacity constraints jointly, allowing occasional replication."""
    if p.shape != (len(groups), counts.shape[1]) or not np.isfinite(p).all() or (p < 0).any():
        raise ValueError("Invalid probability matrix")
    out = p.copy()
    for g in np.unique(groups[groups >= 0]):
        rows = groups == g
        occupied = counts[g] > 0
        if not occupied.any() or occupied.all():
            continue
        scores = p[rows].astype(float) + 1e-5
        scores[:, occupied] *= 0.025
        # Normalize row sums while penalizing column sums above one.
        # Cap the penalty if a group has more queries than free sites.
        scores /= scores.sum(1, keepdims=True)
        factor = np.ones(p.shape[1])
        for _ in range(12):
            mass = scores * factor
            mass /= mass.sum(1, keepdims=True)
            factor = np.clip(factor / mass.sum(0).clip(min=1e-6), 0.025, 1)
        out[rows] = mass
    return out


def auxiliary(x, cats):
    import torch

    from .common import Run
    from .companion import impute

    run = Run()
    torch.cuda.reset_peak_memory_stats()
    peer = impute(run, x, cats)
    torch.cuda.synchronize()
    return peer, run.calls, run.fit, torch.cuda.max_memory_allocated()


def combine(run, x, cats, cache, executor):
    from .companion import pool
    from .mutual import guarded
    from .reconcile import estimate
    from .support import posterior

    future = executor.submit(auxiliary, x, cats)
    partitions = sites(x, cats)
    samples = {}
    primary = estimate(run, x, cats, cache, samples=samples)
    peer, calls, fit, peak = future.result()
    run.calls += calls
    run.fit += fit
    variants = {k: primary["half"].copy() for k in ("fine", "combined", "assigned", "split")}
    for j, b in peer.items():
        seen = x.iloc[:, j].notna().to_numpy()
        obs = x.iloc[seen, j].to_numpy(float)
        levels = np.unique(obs)
        if len(levels) == 1:
            continue
        if j not in samples:
            raise ValueError("Missing primary forecast")
        a = samples[j]
        if j in cats or len(levels) <= 10:
            p = pool(a, b, "geometric")
            p /= p.sum(1, keepdims=True)
            for out in variants.values():
                out[~seen, j] = levels[p.argmax(1)] if j in cats else p @ levels
            continue
        for k, out in variants.items():
            ref = primary["base" if k == "fine" else "half"][~seen, j]
            out[~seen, j] = pool(ref, b, "geometric", obs.std())
        if j in partitions:
            support, groups, counts = partitions[j]
            p = posterior(a, support, None, None)
            value = allocate(p, groups, counts) @ support
            use = groups >= 0
            rows = np.flatnonzero(~seen)[use]
            variants["assigned"][rows, j] = value[use]
            variants["split"][rows, j] = 0.5 * (value[use] + variants["combined"][rows, j])
    outputs, info = guarded(x, cats, variants["combined"], alternatives=variants)
    return outputs, dict(**info, peer_peak=peak, grids=len(partitions))
