"""Represent an unknown predictor by the expected basis vector under training marginals."""

import numpy as np
import pandas as pd


def transform(x, q):
    if not x.columns.equals(q.columns):
        raise ValueError("Unaligned predictors")
    if x.shape[1] > 64 or len(x) > 8192 or len(q) > 8192:
        raise ValueError("Outside feature budget")
    blocks = []
    for c in x:
        obs = x[c].dropna()
        if obs.nunique() < 2:
            continue
        s = pd.concat([x[c], q[c]], ignore_index=True)
        if pd.api.types.is_numeric_dtype(x[c]):
            values = s.to_numpy(float)
            ref = np.sort(obs.to_numpy(float))
            ranks = (np.searchsorted(ref, values, "left") + np.searchsorted(ref, values, "right")) / len(
                ref
            ) - 1
            # Negative/positive parts retain linear rank and distinguish uncertainty at the center.
            features = np.column_stack([ranks.clip(max=0), ranks.clip(min=0)])
            valid = np.isfinite(values)
        else:
            levels = obs.value_counts().index
            codes = levels.get_indexer(s)
            valid = codes >= 0
            features = (codes[:, None] == np.arange(min(6, len(levels) - 1))).astype(float)
        features -= features[: len(x)][valid[: len(x)]].mean(0)
        features[~valid] = 0
        blocks.append(features)
    if not blocks:
        raise ValueError("No variable predictor")
    table = np.column_stack(blocks)
    names = [f"basis_{j}" for j in range(table.shape[1])]
    return pd.DataFrame(table[: len(x)], columns=names, index=x.index), pd.DataFrame(
        table[len(x) :], columns=names, index=q.index
    )


def forecast(run, x, q, y, metric):
    from .companion import supervised, thin_context
    from .latent_down import reference
    from .shortcut import route
    from .specialist import predict

    action = route(x.isna(), q.isna())[0]
    if action == "project":
        base = peer = reference(run, x, q, y, metric)
    else:
        base = predict(run, x, q, y, metric, adapt=False)[0]
        train = thin_context(x, q.isna())[0] if action == "half" else x
        a, b = transform(train, q)
        peer = supervised(run, a, b, y, metric)
    return {
        k: base + w * (peer - base)
        for k, w in (("base", 0), ("light", 0.25), ("equal", 0.5), ("peer", 1))
    }, dict(action=action)
