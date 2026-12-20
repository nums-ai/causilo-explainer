"""Use bidirectional associations to recover less common categorical outcomes."""

import time

import numpy as np
import pandas as pd

from .compact import refine
from .neighborhood import small_trees
from .propagate import binary


def correct(x, q, base, deadline):
    cats = x.select_dtypes(exclude="number").columns
    vocab = {c: x[c].value_counts().index for c in cats}
    codes = {c: vocab[c].get_indexer(pd.concat([x[c], q[c]], ignore_index=True)) for c in cats}
    changed = 0
    out = base.copy()
    for c in cats:
        y = codes[c][: len(x)]
        k = len(vocab[c])
        if k < 3 or time.perf_counter() > deadline:
            continue
        rows = np.flatnonzero(q[c].isna())
        if not len(rows):
            continue
        confidence = np.full(len(rows), 0.4)
        best = vocab[c].get_indexer(base.iloc[rows][c]).copy()
        for src in cats:
            if src == c:
                continue
            code = codes[src][: len(x)]
            test = codes[src][len(x) + rows]
            ok = (code >= 0) & (y >= 0)
            pair = code[ok] * k + y[ok]
            keys, freq = np.unique(pair, return_counts=True)
            a, b = keys // k, keys % k
            m = len(vocab[src])
            total_src = np.bincount(code[ok], minlength=m)
            total_dst = np.bincount(y[ok], minlength=k)
            score = 2 * freq / (total_src[a] + total_dst[b] + 1)
            # Require transferable evidence beyond isolated singletons.
            reliable = (freq >= 2) & (score > 0.5)
            if freq[reliable].sum() < 0.04 * max(1, len(pair)):
                continue
            weights = np.zeros(m)
            np.maximum.at(weights, a, score)
            top = score == weights[a]
            mapped = np.zeros(m, dtype=int)
            mapped[a[top]] = b[top]
            use = (test >= 0) & (weights[test] > confidence)
            best[use] = mapped[test[use]]
            confidence[use] = weights[test[use]]
        changed += int((best != vocab[c].get_indexer(base.iloc[rows][c])).sum())
        out.iloc[rows, out.columns.get_loc(c)] = vocab[c].take(best).to_numpy()
    return out, changed


def solve(run, x, q, device, start):
    if all(x[c].nunique() == 2 for c in x):
        frames, info = binary(x, q, device, start + 38, reverse=True)
    else:
        initial, trees = small_trees(x, q, start + 15, sparse_fallback="median")
        base = initial["trees"]
        modified, nchanges = correct(x, q, base, start + 16)
        elapsed = time.perf_counter() - start
        out, n, cells = refine(
            run,
            x,
            q,
            modified,
            start + 45,
            share=True,
            max_rows=1280,
            max_targets=128,
            max_features=48,
            max_queries=416,
        )
        frames = {"reciprocal": out}
        info = dict(
            trees=trees, base_seconds=elapsed, tfm_targets=n, tfm_queries=cells, changes=nchanges
        )
    for frame in frames.values():
        if frame.isna().to_numpy().any():
            raise ValueError("Incomplete")
        obs = q.notna().to_numpy()
        np.testing.assert_array_equal(q.to_numpy()[obs], frame.to_numpy()[obs])
    return frames, info
