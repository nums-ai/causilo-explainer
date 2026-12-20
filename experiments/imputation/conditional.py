"""Parallel pairwise regression, full vocabulary associations and binary classification."""

import time

import numpy as np
import pandas as pd


def moments(a):
    valid = np.isfinite(a).astype(float)
    v = np.nan_to_num(a)
    count = valid.T @ valid
    total = v.T @ valid
    mean = total / np.maximum(count, 1)
    sd2 = np.maximum((v * v).T @ valid - total * mean, 0.0)
    cov = v.T @ v - total * mean.T
    corr = np.divide(
        cov, np.sqrt(sd2 * sd2.T), out=np.zeros_like(cov), where=(sd2 * sd2.T > 1e-20) & (count >= 32)
    )
    np.fill_diagonal(corr, 0.0)
    beta = np.divide(cov, sd2.T, out=np.zeros_like(cov), where=sd2.T > 0)
    return corr, beta, mean - beta * mean.T, count


def numeric(a, b):
    corr, beta, bias, n = moments(a)
    strength = np.minimum(1, abs(corr)) * np.sqrt(n / (n + 15))
    med = np.nanmedian(a, axis=0)
    pred = b.copy()
    for j in range(a.shape[1]):
        remain = ~np.isfinite(b[:, j])
        lo, hi = np.nanmin(a[:, j]), np.nanmax(a[:, j])
        pred[remain, j] = med[j]
        for i in np.argsort(-strength[j])[:12]:
            if strength[j, i] < 0.45 or not remain.any():
                break
            use = remain & np.isfinite(b[:, i])
            pred[use, j] = np.clip(beta[j, i] * b[use, i] + bias[j, i], lo, hi)
            remain[use] = False
    return pred


def associations(x, q, limit):
    vocab = [x[c].value_counts().index for c in x]
    codes = np.stack(
        [
            levels.get_indexer(pd.concat([x[c], q[c]], ignore_index=True))
            for c, levels in zip(x, vocab, strict=True)
        ]
    )
    n = len(x)
    out = q.copy()
    for j, c in enumerate(x):
        y = codes[j, :n]
        k = len(vocab[j])
        rows = np.flatnonzero(q[c].isna())
        best = np.zeros(len(rows), dtype=int)
        prior = np.bincount(y[y >= 0], minlength=k) / max((y >= 0).sum(), 1)
        confidence = np.full(len(rows), prior.max() * 0.7)
        if time.perf_counter() < limit and k > 1:
            for i, src in enumerate(codes):
                if i == j:
                    continue
                m = len(vocab[i])
                xq = src[n + rows]
                valid = (src[:n] >= 0) & (y >= 0)
                pair = src[:n][valid] * k + y[valid]
                key, freq = np.unique(pair, return_counts=True)
                support = np.bincount(src[:n][valid], minlength=m)
                largest = np.zeros(m, dtype=int)
                np.maximum.at(largest, key // k, freq)
                top = freq == largest[key // k]
                mapping = np.zeros(m, dtype=int)
                mapping[key[top] // k] = key[top] % k
                # Downweight accidental singletons unless the association
                # also reproduces on repeated values of the same feature.
                repeated = support > 1
                purity = (largest[repeated].sum() - repeated.sum()) / max(
                    1, support[repeated].sum() - repeated.sum()
                )
                reliability = max(0, (purity - prior.max()) / max(1e-6, 1 - prior.max()))
                if reliability < 0.025:
                    continue
                prob = (largest + 2 * prior[mapping]) / (support + 2)
                score = (prob * (1 - reliability) + reliability * largest / np.maximum(support, 1)) * (
                    0.75 + 0.25 * reliability
                )
                use = (xq >= 0) & (score[xq] > confidence)
                best[use] = mapping[xq[use]]
                confidence[use] = score[xq[use]]
        out.loc[q[c].isna(), c] = vocab[j].take(best).to_numpy()
    return out


def binary(a, b, device, limit):
    import torch
    from torch.nn import functional as F

    corr, *_ = moments(a)
    np.fill_diagonal(corr, np.nan)
    cols = np.argsort(-abs(corr), axis=1)[:, : min(48, a.shape[1] - 1)]
    idx = torch.as_tensor(cols, device=device)
    y = torch.as_tensor(a, device=device, dtype=torch.float32)
    test = torch.as_tensor(b, device=device, dtype=torch.float32)
    n, d = y.shape

    # Distinguish unknowns from either observed binary level.
    def inputs(z):
        raw = z[:, idx].transpose(0, 1)
        return torch.cat([raw.nan_to_num(), raw.isnan().float()], dim=2)

    torch.manual_seed(42)
    predictions = []
    steps = 0
    for repeat in range(3):
        if repeat and time.perf_counter() > limit:
            break

        def layer(h, k):
            return (torch.randn(d, h, k, device=device) * (2 / h) ** 0.5).requires_grad_(), torch.zeros(
                d, 1, k, device=device, requires_grad=True
            )

        layers = [layer(2 * idx.shape[1], 64), layer(64, 32), layer(32, 1)]
        optimizer = torch.optim.AdamW([v for pair in layers for v in pair], lr=0.015)

        def net(z, training=False):
            h = inputs(z)
            for w, bias in layers[:-1]:
                h = F.dropout(F.relu(torch.baddbmm(bias, h, w)), 0.1, training)
            w, bias = layers[-1]
            return torch.baddbmm(bias, h, w).squeeze(-1).T

        for step in range(400):
            if step % 20 == 0:
                if device == "cuda":
                    torch.cuda.synchronize()
                if time.perf_counter() >= limit:
                    break
            u = y[torch.randint(n, (384,), device=device)]
            p = net(u, True)
            loss = (
                F.binary_cross_entropy_with_logits(p, u.nan_to_num(), reduction="none") * u.isfinite()
            ).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            steps += 1
            if step + 1 in (160, 280, 400):
                with torch.no_grad():
                    predictions.append(torch.cat([net(z).sigmoid() for z in test.split(256)]))
    if not predictions:
        raise TimeoutError("No binary checkpoint")
    return torch.stack(predictions).mean(0).cpu().numpy(), steps


def solve(x, q, device, deadline):
    limit = time.perf_counter() + deadline
    out = q.copy()
    numeric_cols = x.select_dtypes(include="number").columns
    categories = x.columns.difference(numeric_cols, sort=False)
    steps = 0
    if not len(numeric_cols) and all(x[c].nunique() == 2 for c in x):
        levels = [x[c].value_counts().index for c in x]
        v = np.stack(
            [
                lev.get_indexer(pd.concat([x[c], q[c]], ignore_index=True))
                for c, lev in zip(x, levels, strict=True)
            ],
            axis=1,
        ).astype(float)
        v[v < 0] = np.nan
        p, steps = binary(v[: len(x)], v[len(x) :], device, limit)
        for j, c in enumerate(x):
            ok = q[c].isna().to_numpy()
            out.loc[ok, c] = levels[j].take((p[ok, j] > 0.5).astype(int)).to_numpy()
    else:
        if len(numeric_cols):
            out[numeric_cols] = numeric(x[numeric_cols].to_numpy(float), q[numeric_cols].to_numpy(float))
        if len(categories):
            out[categories] = associations(x[categories], q[categories], limit)
    if out.isna().any().any():
        raise ValueError("Incomplete conditional reconstruction")
    for c in q:
        ok = q[c].notna()
        np.testing.assert_array_equal(q.loc[ok, c].to_numpy(), out.loc[ok, c].to_numpy())
    return {"conditional": out}, steps
