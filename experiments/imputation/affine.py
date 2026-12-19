"""Screen near-deterministic numerical dependencies using training observations."""

import numpy as np


def recover(x, q):
    if not x.columns.equals(q.columns):
        raise ValueError("Column mismatch")
    numeric = x.select_dtypes(include="number")
    corr = numeric.corr(min_periods=100).abs().to_numpy()
    candidates = np.argwhere(np.triu(corr >= 0.99999, 1))
    rules = {}
    for i, j in candidates:
        for dest, src in ((i, j), (j, i)):
            c, d = numeric.columns[dest], numeric.columns[src]
            values = x[[c, d]].dropna()
            if len(values) < 100 or values[d].nunique() < 20:
                continue
            slope, offset = np.polyfit(values[d], values[c], 1)
            residual = values[d] * slope + offset - values[c]
            if np.max(np.abs(residual)) > 0.01 * values[c].std():
                continue
            rules.setdefault(c, []).append((d, slope, offset, values[d].min(), values[d].max()))

    def fill(frame):
        out = frame.copy()
        for c, links in rules.items():
            for d, slope, offset, low, high in links:
                use = out[c].isna() & frame[d].between(low, high)
                if use.any():
                    out.loc[use, c] = slope * frame.loc[use, d] + offset
        return out

    return fill(x), fill(q)


def score(run, x, q, y, v, metric):
    from .capacity import score as predict

    a, b = recover(x, q)
    train = int((x.isna() & a.notna()).to_numpy().sum())
    query = int((q.isna() & b.notna()).to_numpy().sum())
    if not train + query:
        return dict(reused=True, train=train, query=query)
    return dict(reused=False, train=train, query=query, **predict(run, a, b, y, v, metric, "hybrid4"))
