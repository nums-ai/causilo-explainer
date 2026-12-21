"""Compress a wide table using replicated class contrasts in training rows only."""

import numpy as np
import pandas as pd


def rank_columns(x, y, cap=12288):
    """Use two disjoint halves to reject class associations caused by small counts."""
    if not x.index.equals(y.index) or y.isna().any() or not 2 <= y.nunique() <= 10:
        raise ValueError("Expected aligned training classes")
    idx = np.random.default_rng(37).permutation(len(y))[:cap]
    half = len(idx) // 2
    labels = np.unique(y, return_inverse=True)[1][idx]
    k = y.nunique()
    frame = x.iloc[idx]
    scores = []
    for col in x:
        z = frame[col]
        values, levels = pd.factorize(z)
        if pd.api.types.is_numeric_dtype(z) and len(levels) > 16:
            ranks = z.rank(pct=True).to_numpy(float)
            values = np.where(values >= 0, np.minimum(15, np.floor(16 * ranks)), -1).astype(int)
        # A missing value is its own level. Center within each half.
        levels = values.max() + 2
        codes = (values + 1) * k + labels
        counts = np.bincount(
            codes + (np.arange(len(idx)) >= half) * levels * k, minlength=2 * levels * k
        ).reshape(2, levels, k)
        size = counts.sum(2, keepdims=True)
        expected = size * counts.sum(1, keepdims=True) / counts.sum((1, 2), keepdims=True)
        residual = (counts - expected) / np.sqrt(expected + 2)
        scores.append((residual[0] * residual[1]).sum() / len(idx))
    return np.array(scores)


def select(x, y, limit=48):
    rank = rank_columns(x, y)
    take = np.argsort(-rank, kind="stable")[: min(limit, len(rank))]
    return x.columns[np.sort(take)]


def peer(run, x, q, y, metric):
    from .specialist import predict

    if x.shape[1] <= 64 or x.shape[1] > 4096 or len(x) > 40000 or len(q) > 20480:
        raise ValueError("Outside wide classification budget")
    columns = select(x, y)
    return predict(run, x[columns], q[columns], y, metric, adapt=False, seed=137)[0]


def compare(root):
    from .fixed_report import KEYS
    from .paired import read

    x = read(root, "screen_wide").set_index(KEYS)
    prior = read(root, "wide_peer").set_index(KEYS)
    if (
        len(x) != 8
        or not x.index.is_unique
        or not x.index.sort_values().equals(prior.index.sort_values())
    ):
        raise ValueError("Incomplete paired cases")
    base = prior.variants.map(lambda v: v["native"]["loss"]).loc[x.index]
    np.testing.assert_allclose(x.variants.map(lambda v: v["native"]["loss"]), base, rtol=1e-5, atol=1e-7)
    for k in x.variants.iloc[0]:
        x[k] = 100 * (1 - x.variants.map(lambda v: v[k]["loss"]) / base)
    print(
        x.reset_index()[["dataset", "shift", "seconds", "extra_seconds", "peer", "light", "equal"]]
        .round(4)
        .to_string(index=False)
    )
    print("mean", x.groupby("dataset")[["peer", "light", "equal"]].mean())
    print("max bytes", x.peak.max(), "warm", x.warm_seconds.str[0].dropna().tolist())


if __name__ == "__main__":
    import sys
    from pathlib import Path

    if "--compare" in sys.argv:
        compare(Path("experiments/runs"))
    else:
        from .wide_peer import main

        main(screen=True)
