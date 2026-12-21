"""Validate repeated single and paired keys on observed rows before copying values."""

from itertools import combinations

import numpy as np
import pandas as pd


def predict(x, cats, base):
    table = x.to_numpy(float)
    n, d = table.shape
    if n > 2048 or d > 32:
        raise ValueError("Small tables only")
    known = np.isfinite(table)
    encoded = np.column_stack([pd.factorize(col)[0] for col in table.T])
    # A group gives a recommendation only when all observed labels agree.
    # Assess it using the rows with at least one *other* observed response.
    priority = np.zeros((n, d))
    proposal = base.copy()
    scale = np.nanstd(table, axis=0)
    for width in (1, 2):
        for key in combinations(range(d), width):
            good = known[:, key].all(axis=1)
            if good.sum() < 100:
                continue
            code = encoded[good, key[0]]
            if width == 2:
                code = code * (n + 1) + encoded[good, key[1]]
            _, gid, count = np.unique(code, return_inverse=True, return_counts=True)
            if count[count >= 2].sum() < 64 or len(count) < 2:
                continue
            rows = np.flatnonzero(good)
            size = np.zeros((len(count), d), int)
            lo = np.full_like(size, np.inf, dtype=float)
            hi = -lo
            np.add.at(size, gid, known[rows])
            np.fmin.at(lo, gid, table[rows])
            np.fmax.at(hi, gid, table[rows])
            checks = np.where(size >= 2, size, 0)
            repeated = checks.sum(0)
            consistent = (checks * (lo == hi)).sum(0)
            # Require variation among corroborated groups to avoid trusting
            # the modal level of a rare binary or zero-inflated response.
            clean = (checks > 0) & (lo == hi)
            varied = np.any(clean & (lo != np.min(np.where(clean, lo, np.inf), axis=0)), axis=0)
            trust = (consistent - 2) / repeated.clip(min=1)
            keep = (repeated >= 48) & (trust >= 0.95) & varied & (scale > 0)
            keep[list(key)] = False
            for j in np.flatnonzero(keep):
                support = size[gid, j]
                valid = (lo[gid, j] == hi[gid, j]) & ~known[rows, j] & (support > 0)
                weight = trust[j] * support / (support + 0.25)
                take = valid & (priority[rows, j] < weight)
                proposal[rows[take], j] = lo[gid[take], j]
                priority[rows[take], j] = weight[take]
    blend = base + priority * (proposal - base)
    if len(cats):
        blend[:, cats] = np.where(priority[:, cats] >= 0.85, proposal[:, cats], base[:, cats])
    return dict(copy=proposal, weighted=blend, original=base), dict(proposals=int((priority > 0).sum()))
