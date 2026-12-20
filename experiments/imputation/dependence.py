"""Average one-dependence classifiers with missing evidence marginalized."""

import time

import numpy as np


def encode(table, cats):
    blocks, layout = [], []
    for j, col in enumerate(table.T):
        mask = np.isfinite(col)
        values = col[mask]
        levels, codes = np.unique(values, return_inverse=True)
        discrete = j in cats or len(levels) <= 10
        if not len(levels) or (discrete and len(levels) > 64):
            raise ValueError("Unsupported target")
        if not discrete:
            edges = np.unique(np.quantile(values, np.arange(1, 13) / 13))
            _, codes = np.unique(np.searchsorted(edges, values), return_inverse=True)
        block = np.zeros((len(col), codes.max() + 1), np.float32)
        block[mask, codes] = 1
        offset = sum(b.shape[1] for b in blocks)
        means = np.bincount(codes, weights=values) / np.bincount(codes)
        layout.append((slice(offset, offset + len(means)), means, discrete))
        blocks.append(block)
    return np.concatenate(blocks, axis=1), layout


def estimate(run, x, cats, device="cuda"):
    import torch

    if len(x) > 8192 or x.shape[1] > 32:
        raise ValueError("Small-table screen")
    start = time.monotonic()
    raw, layout = encode(x.to_numpy(float), cats)
    z = torch.as_tensor(raw, device=device)
    group = torch.zeros(z.size(1), len(layout), device=device)
    for j, (cols, _, _) in enumerate(layout):
        group[cols, j] = 1
    different = 1 - group @ group.T

    def total(count):
        return (count @ group) @ group.T

    out = {}
    for j, (cols, means, discrete) in enumerate(layout):
        # For each target class, count co-observations of parent and child.
        # Missing labels have zero membership in every class.
        labels = z[:, cols].T
        rows = labels.sum(0) == 0
        evidence = z[rows]
        count = labels.sum(1)
        prior = count / count.sum()
        marginal = labels @ z
        base = marginal.sum(0) + 0.5
        base /= total(base)
        naive = (marginal + 5 * base) / (total(marginal) + 5)
        joint = (labels[:, :, None] * z).transpose(1, 2) @ z
        # Back off to class-conditional child frequencies for sparse parents.
        conditional = (joint + 16 * naive[:, None, :]) / (total(joint) + 16)
        log_ratio = (conditional / base).log() * different
        scores = (log_ratio @ evidence.T).transpose(1, 2) + (naive / base).log()[:, None, :]
        post = (scores * 0.7 + prior.log()[:, None, None]).softmax(0)
        n = evidence.sum(1, keepdim=True)
        p = ((post * evidence).sum(-1).T + (n == 0) * prior) / n.clamp_min(1)
        p = p.cpu().numpy().astype(float)
        out[j] = p if discrete else p @ means
    run.fit += time.monotonic() - start
    return out
