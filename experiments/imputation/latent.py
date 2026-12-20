"""Observed-data latent class model with component-wise conditional means."""

import os
import time

import numpy as np
import pandas as pd


def encode(x, q, cats):
    """Training quantile bins or categorical levels. Unknowns contribute no evidence."""
    blocks = []
    owners = []
    for j, c in enumerate(x):
        a = x[c]
        values = pd.concat([a, q[c]], ignore_index=True)
        if j in cats or a.nunique() <= 10:
            levels = a.value_counts().index[:24]
            codes = levels.get_indexer(values)
            k = len(levels)
        else:
            cut = np.unique(np.nanquantile(a.to_numpy(float), np.arange(1, 12) / 12))
            codes = np.searchsorted(cut, values.to_numpy(float))
            codes[values.isna()] = -1
            k = len(cut) + 1
        if k:
            blocks.append((codes[:, None] == np.arange(k)).astype(np.float32))
            owners.extend([j] * k)
    return np.hstack(blocks), np.asarray(owners)


def fit(x, q, cats, targets, seconds=8, device=None):
    """Fit on x. Only read posterior outputs at missing query coordinates."""
    import torch

    start = time.monotonic()
    device = device or os.getenv("IMPUTE_DEVICE", "cuda")
    raw, owners = encode(x, q, cats)
    n = len(x)
    z = torch.as_tensor(raw, device=device)
    owner = torch.as_tensor(owners, device=device)

    def total(count):
        group = count.new_zeros((*count.shape[:-1], len(x.columns)))
        group.index_add_(-1, owner, count)
        return group.index_select(-1, owner)

    count = z[:n].sum(0)
    prior = (count + 0.1) / total(count + 0.1)
    # Several independent starts share the same dense products.
    k = min(64, max(4, n // 28))
    g = torch.Generator(device=device).manual_seed(947)
    seed = z[torch.randint(n, (6, k), device=device, generator=g)]
    logp = ((seed + prior) / (total(seed) + 1)).clamp_min(1e-7).log()
    logmix = z.new_zeros((6, 1, k))
    for i in range(36):
        if i % 6 == 0:
            if device == "cuda":
                torch.cuda.synchronize()
            if time.monotonic() - start > seconds:
                raise TimeoutError("latent fit deadline")
        resp = (z[:n] @ logp.transpose(1, 2) + logmix).softmax(-1)
        stats = resp.transpose(1, 2) @ z[:n] + 2 * prior
        logp = (stats / total(stats)).clamp_min(1e-7).log()
        logmix = (resp.sum(1, keepdim=True) + 1).log()
    posterior = (z[n:] @ logp.transpose(1, 2) + logmix).softmax(-1)
    result = {}
    for j in targets:
        c = x.columns[j]
        ok = x[c].notna().to_numpy()
        missing = q[c].isna().to_numpy()
        if not missing.any():
            continue
        if not ok.any():
            raise ValueError("Unobserved target")
        y = x[c].to_numpy()
        if j in cats or x[c].nunique() <= 10:
            levels = np.unique(y[ok])
            label = (y[:, None] == levels).astype(float)
        else:
            label = np.nan_to_num(y.astype(float))[:, None]
        val = torch.as_tensor(label, dtype=z.dtype, device=device)
        flag = torch.as_tensor(ok, dtype=z.dtype, device=device)[:, None]
        means = (resp.transpose(1, 2) @ val + val.sum(0) / flag.sum()) / (
            resp.transpose(1, 2) @ flag + 1
        )
        pred = (posterior @ means).mean(0).cpu().numpy()[missing]
        result[j] = pred if pred.shape[1] > 1 or j in cats else pred[:, 0]
    return result


def supervised(x, q, y, reg):
    """Only training outcomes are observed. Query outcomes never enter this API."""
    rng = np.random.default_rng(42)
    rows = rng.choice(len(x), min(len(x), 8192), replace=False)
    cols = np.sort(rng.choice(x.shape[1], min(x.shape[1], 128), replace=False))
    a = x.iloc[rows, cols].copy()
    b = q.iloc[:, cols].copy()
    cats = {j for j, c in enumerate(a) if not pd.api.types.is_numeric_dtype(a[c])}
    target = len(cols)
    name = "__response__"
    if name in a:
        raise ValueError("Reserved column")
    if reg:
        a[name] = y.iloc[rows].to_numpy(float)
    else:
        classes = sorted(y.unique())
        a[name] = pd.Index(classes).get_indexer(y.iloc[rows])
        if a[name].nunique() != len(classes):
            raise ValueError("Missing training class in sample")
        cats.add(target)
    b[name] = np.nan
    out = fit(a, b, cats, [target])[target]
    if reg and out.ndim == 2:
        out = out @ np.unique(a[name])
    return out
