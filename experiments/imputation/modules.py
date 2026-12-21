"""Match repeated subsets of a design even when other columns vary."""

import numpy as np
import pandas as pd


def discover(x, stats):
    import torch

    total, matches, _ = stats
    # A target can only add evidence. Screen once, subtract it before
    # deciding which pairs support any validation or prediction.
    floor = np.log(len(x)) + 2
    i, k = torch.where(torch.triu((total >= floor) & (matches >= 2), diagonal=1))
    if not len(i) or len(i) > 32 * len(x):
        return {}
    scores = total[i, k].cpu().numpy()
    count = matches[i, k].cpu().numpy()
    i, k = i.cpu().numpy(), k.cpu().numpy()
    result = {}
    # Find coordinates stable across unusually similar rows. Re-test
    # membership without the target to avoid self-confirming votes.
    table = x.to_numpy(float)
    valid = np.isfinite(table[i]) & np.isfinite(table[k])
    equal = table[i] == table[k]
    for j, c in enumerate(x):
        if isinstance(x[c].dtype, pd.CategoricalDtype):
            continue
        v = x[c].to_numpy(float)
        seen = np.isfinite(v)
        if seen.all() or seen.sum() < 50:
            continue
        _, inv, freq = np.unique(v[seen], return_counts=True, return_inverse=True)
        if (freq / freq.sum()) @ (freq / freq.sum()) > 0.35:
            continue
        surprise = np.zeros(len(v))
        surprise[seen] = np.minimum(5, np.log(seen.sum() / freq[inv]))
        same = v[i] == v[k]
        score = scores - same * surprise[i]
        use = (score >= floor + 0.01) & (count - same >= 2)
        if use.sum() < 20:
            continue
        support = valid[use].sum(0)
        stable = (support >= 20) & (equal[use].sum(0) >= 0.88 * support)
        stable[j] = False
        if stable.sum() < 2:
            continue
        use &= ~np.any((valid & ~equal)[:, stable], axis=1)
        check = use & seen[i] & seen[k]
        if check.sum() < 20 or same[check].mean() < 0.97:
            continue
        if np.mean((v[i[check]] - v[k[check]]) ** 2) > 0.05 * np.var(v[seen]):
            continue
        if len(np.unique(np.r_[i[check], k[check]])) < 24:
            continue
        # Require unanimous observed responses at each query.
        use &= seen[i] != seen[k]
        a, b = i[use], k[use]
        target = np.where(seen[a], b, a)
        donor = np.where(seen[a], a, b)
        lo, hi = np.full(len(v), np.inf), np.full(len(v), -np.inf)
        np.minimum.at(lo, target, v[donor])
        np.maximum.at(hi, target, v[donor])
        ids = np.flatnonzero(lo == hi)
        if len(ids):
            result[j] = ids, lo[ids]
    return result


def refine(base, suggestions):
    result = {"control": base.copy(), "partial": base.copy(), "copy": base.copy()}
    for j, (rows, values) in suggestions.items():
        result["partial"][rows, j] = (base[rows, j] + values) / 2
        result["copy"][rows, j] = values
    return result
