"""Predict from partial row matches without trusting frequent coincidences."""

import os

import numpy as np


def concordance(x, device):
    import torch

    n, p = x.shape
    if n > 2048 or p > 64:
        raise ValueError("Small-table experiment only")
    total = torch.zeros((n, n), device=device)
    misses = torch.zeros_like(total)
    matches = torch.zeros_like(total)
    for c in x:
        # A query missing the target contributes exactly zero along that column.
        v = torch.as_tensor(x[c].to_numpy(float, copy=True), device=device)
        observed = v.isfinite()
        paired = observed[:, None] & observed[None, :]
        same = (v[:, None] == v[None, :]) & paired
        surprise = (observed.sum() / same.sum(1).clamp_min(1)).log().clamp(0, 5)
        total += same * surprise[:, None]
        matches += same
        misses += paired & ~same
    return total, matches, misses


def apply(x, cats, outputs, device=None):
    """Prior odds penalize searching across all rows. Average tied donors."""
    import torch

    device = device or os.getenv("IMPUTE_DEVICE", "cuda")
    evidence, matches, misses = concordance(x, device)
    result = {name: outputs.copy() for name in ("exact", "tolerant", "strong")}
    for j, c in enumerate(x):
        missing = x[c].isna().to_numpy()
        y = x[c].to_numpy(float)[~missing]
        if not missing.any() or len(y) < 2:
            continue
        levels, codes = np.unique(y, return_inverse=True)
        label = np.eye(len(levels))[codes] if j in cats else y[:, None]
        response = torch.as_tensor(label, device=device, dtype=evidence.dtype)
        rows = torch.as_tensor(np.flatnonzero(missing), device=device)
        cols = torch.as_tensor(np.flatnonzero(~missing), device=device)
        a, b, d = (m[rows[:, None], cols] for m in (evidence, matches, misses))
        for name, penalty, extra in [("exact", 1000, 3), ("tolerant", 5, 3), ("strong", 1000, 7)]:
            logit = (a - d * penalty).masked_fill(b < 2, -1000)
            votes = (logit - np.log(len(y)) - extra).clamp(-80, 40).exp()
            mass = votes.sum(1)
            probs = ((votes @ response) / mass[:, None].clamp_min(1e-25)).cpu().numpy()
            weight = (mass / (1 + mass)).cpu().numpy()
            base = outputs[missing, j]
            if j in cats:
                guess = np.where(weight > 0.5, levels[probs.argmax(1)], base)
            else:
                guess = base + weight * (probs[:, 0] - base)
            result[name][missing, j] = guess
    return result
