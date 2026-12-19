"""Conservative transductive matching using only jointly observed features."""

import numpy as np


def match(x, *, min_shared=3, odds=100, chunk=256, validate=False):
    """Return unanimous observed donor values or NaN when evidence is weak."""
    x = np.asarray(x, dtype=float)
    present = np.isfinite(x)
    out = np.full_like(x, np.nan)
    validation = np.full_like(x, np.nan)
    evidence = np.zeros_like(x)
    for j in range(x.shape[1]):
        vals = x[present[:, j], j]
        if len(vals):
            _, codes, counts = np.unique(vals, return_inverse=True, return_counts=True)
            evidence[present[:, j], j] = -np.log(counts[codes] / len(vals))
    for start in range(0, len(x), chunk):
        stop = min(start + chunk, len(x))
        size = (stop - start, len(x))
        conflicts = np.zeros(size, np.int32)
        shared = np.zeros(size, np.int32)
        info = np.zeros(size)
        for j in range(x.shape[1]):
            both = present[start:stop, j, None] & present[None, :, j]
            conflicts += both & (x[start:stop, j, None] != x[None, :, j])
            shared += both
            info += both * evidence[start:stop, j, None]
        threshold = np.log(odds * len(x))
        if validate:
            # Exclude the target column from agreement, count and information.
            possible = (conflicts <= 1) & (shared > min_shared) & (info >= threshold)
            np.fill_diagonal(possible[:, start:stop], False)
            for i in np.flatnonzero(possible.any(axis=1)):
                row = start + i
                idx = np.flatnonzero(possible[i])
                for j in np.flatnonzero(present[row]):
                    ok = (
                        present[idx, j]
                        & (conflicts[i, idx] == (x[idx, j] != x[row, j]))
                        & (info[i, idx] - evidence[row, j] >= threshold)
                    )
                    vals = x[idx[ok], j]
                    if len(vals) and np.all(vals == vals[0]):
                        validation[row, j] = vals[0]
        valid = (conflicts == 0) & (shared >= min_shared) & (info >= threshold)
        np.fill_diagonal(valid[:, start:stop], False)
        for i in np.flatnonzero(valid.any(axis=1)):
            donors = x[valid[i]]
            for j in np.flatnonzero(~present[start + i]):
                values = donors[:, j]
                values = values[np.isfinite(values)]
                if len(values) and np.all(values == values[0]):
                    out[start + i, j] = values[0]
    if validate:
        n = np.isfinite(validation).sum(axis=0)
        hits = (validation == x).sum(axis=0)
        out[:, (n < 8) | (hits < 0.9 * n)] = np.nan
    return out
