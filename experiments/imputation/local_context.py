"""Supply local estimates beside missing numeric predictors, after target exclusion."""

import numpy as np
import pandas as pd


def augment(x, q, device="cuda"):
    import torch

    if not x.columns.equals(q.columns):
        raise ValueError("Misaligned context")
    if not (64 <= len(x) <= 2048 and len(q) <= 2048 and 2 <= len(x.columns) <= 32):
        return x, q
    values = pd.concat([x, q], ignore_index=True)
    ranks = []
    numeric = []
    distances = None
    for j, c in enumerate(x):
        ref = x[c].dropna()
        if ref.nunique() < 2:
            continue
        col = values[c]
        if pd.api.types.is_numeric_dtype(x[c]):
            obs = np.sort(ref.to_numpy(float))
            v = col.to_numpy(float)
            z = (np.searchsorted(obs, v, side="left") + np.searchsorted(obs, v, side="right")) / len(
                obs
            ) - 1
            z[~np.isfinite(v)] = np.nan
            a = torch.as_tensor(z, device=device, dtype=torch.float32)
            gap = (a[:, None] - a[None, : len(x)]).abs().clamp(max=1.0)
            if col.isna().any():
                numeric.append(c)
                ranks.append(a)
        else:
            ids = pd.Index(ref.unique()).get_indexer(col)
            a = torch.as_tensor(np.where(ids >= 0, ids, np.nan), device=device, dtype=torch.float32)
            gap = (a[:, None] != a[None, : len(x)]).float()
        # Missing donors incur the expected distance. A missing query
        # predictor contributes nothing to choosing that row's neighbors.
        gap[:, ~a[: len(x)].isfinite()] = 0.75
        gap[~a.isfinite()] = 0
        distances = gap if distances is None else distances + gap
    if not ranks:
        return x, q
    distances.fill_diagonal_(torch.inf)
    scores, ids = distances.topk(24, largest=False)
    weights = (-scores * 2).softmax(1)[:, :, None]
    z = torch.stack(ranks, dim=1)
    donors = z[ids]
    support = (weights * donors.isfinite()).sum(1)
    estimate = (weights * donors.nan_to_num()).sum(1) / (support + 0.1)
    # Retain the observed rank, and the original column including gaps.
    fields = torch.where(z.isfinite(), z, estimate).cpu().numpy()
    names = ["__local_" + str(c) for c in numeric]
    if set(names).intersection(x.columns):
        raise ValueError("Reserved feature")
    return (
        pd.concat([x, pd.DataFrame(fields[: len(x)], columns=names, index=x.index)], axis=1),
        pd.concat([q, pd.DataFrame(fields[len(x) :], columns=names, index=q.index)], axis=1),
    )
