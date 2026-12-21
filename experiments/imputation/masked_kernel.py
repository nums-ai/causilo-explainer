"""A bounded kernel ridge peer with training-only marginal feature maps."""

import numpy as np
import pandas as pd

WEIGHTS = {"original": 0.0, "light": 0.08, "quarter": 0.25, "half": 0.5}


def features(x, q):
    """Numeric grid similarities and categorical matches, with missing mapped to zero."""
    if not x.columns.equals(q.columns):
        raise ValueError("Misaligned predictors")
    blocks = []
    for col in x:
        train = x[col].dropna()
        if train.nunique() < 2:
            continue
        if pd.api.types.is_numeric_dtype(train) and train.nunique() > 10:
            a = np.sort(train.to_numpy(float))
            z = np.r_[x[col].to_numpy(float), q[col].to_numpy(float)]
            rank = (np.searchsorted(a, z) + np.searchsorted(a, z, side="right")) / (2 * len(a))
            # Integrate over adjacent centers to avoid arbitrary cut discontinuities.
            block = np.maximum(0, 1 - np.abs(rank[:, None] * 8 - np.arange(9)))
            valid = np.isfinite(z)
        else:
            levels = pd.Index(train.unique())
            if len(levels) > 32:
                continue
            codes = np.r_[levels.get_indexer(x[col]), levels.get_indexer(q[col])]
            valid = codes >= 0
            block = np.eye(len(levels))[codes]
        block -= block[: len(x)][valid[: len(x)]].mean(0)
        block[~valid] = 0
        blocks.append(block)
    return np.column_stack(blocks) / np.sqrt(len(blocks)) if blocks else None


def forecast(x, q, y, reg, device="cuda"):
    import torch

    if not x.index.equals(y.index) or len(x) < 8 or x.shape[1] > 64 or len(q) > 8192:
        raise ValueError("Unsupported training context")
    if len(x) > 2048:
        rows = np.random.default_rng(53).choice(len(x), 2048, replace=False)
    else:
        rows = np.arange(len(x))
    z = features(x.iloc[rows], q)
    if z is None:
        return None, 0.0
    target = (
        y.to_numpy(float)[:, None] if reg else np.eye(y.nunique())[np.unique(y, return_inverse=True)[1]]
    )
    n = len(rows)
    a = torch.as_tensor(z, device=device, dtype=torch.float64)
    b = torch.as_tensor(target[rows], device=device, dtype=a.dtype)
    # The product includes pairwise and three-way interactions. A constant
    # component fits the intercept inside each leave-one-out solve.
    k = (1 + a @ a[:n].T) ** 3
    gram = k[:n]
    factors = torch.tensor([0.02, 0.25, 3.0], device=device, dtype=a.dtype)
    eye = torch.eye(n, device=device, dtype=a.dtype)
    inverse = torch.cholesky_inverse(torch.linalg.cholesky(gram[None] + factors[:, None, None] * eye))
    weights = inverse @ b
    errors = weights / inverse.diagonal(dim1=1, dim2=2).unsqueeze(2)
    risk = errors.square().mean(dim=(1, 2))
    best = int(risk.argmin())
    signal = float((1 - risk[best] / b.var(dim=0, correction=0).mean().clamp_min(1e-12)).clamp(0, 1))
    p = (k[n:] @ weights[best]).cpu().numpy()
    if reg:
        return p[:, 0].clip(target.min(), target.max()), signal
    p = np.maximum(p, 1e-6)
    return p / p.sum(1, keepdims=True), signal


def reconstruct(x, cats, base, samples, peer):
    from .companion import pool

    result = {key: base.copy() for key in WEIGHTS}
    strengths = []
    for j, c in enumerate(x):
        if j not in samples:
            continue
        train = x[c].notna().to_numpy()
        if train.sum() < 8:
            continue
        predictors = x.drop(columns=c)
        obs = x.loc[train, c]
        p, signal = forecast(predictors.loc[train], predictors.loc[~train], obs, j not in cats)
        if p is None or not signal:
            continue
        strengths.append(signal)
        if j in cats:
            levels = np.unique(obs)
            ref = pool(samples[j], peer[j], "geometric")
            ref /= ref.sum(1, keepdims=True)
        else:
            ref = base[~train, j]
        for k, w in WEIGHTS.items():
            if w:
                pred = ref + w * np.sqrt(signal) * (p - ref)
                result[k][~train, j] = levels[pred.argmax(1)] if j in cats else pred
    return result, dict(
        active_columns=len(strengths), signal=float(np.mean(strengths)) if strengths else 0.0
    )


def downstream(run, x, q, y, metric):
    from .record_match import lookup
    from .shortcut import route
    from .specialist_pool import block_peer, estimate

    if route(x.isna(), q.isna())[0] == "project":
        ref = block_peer(run, x, q, y, metric)[0]["light"]
    else:
        ref = estimate(run, x, q, y, metric)[0]["half"]
    donor, conf, count = lookup(x, q, y, metric)
    if count and conf > 0.8:
        ref += np.clip((conf - 0.8) * 4, 0, 0.8) * np.nan_to_num(donor - ref)
    p, signal = forecast(x, q, y, metric == "rmse")
    if p is None:
        p = ref
    return {k: ref + w * np.sqrt(signal) * (p - ref) for k, w in WEIGHTS.items()}, dict(
        affected=len(q) if signal else 0, signal=signal
    )
