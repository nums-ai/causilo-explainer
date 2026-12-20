"""One joint masked Gaussian fit with rank-normal and nominal coordinates."""

import time

import numpy as np

from .conditional_em import posterior


def design(table, cats):
    from scipy.special import ndtri

    pieces = []
    layout = []
    for j, col in enumerate(table.T):
        active = np.isfinite(col)
        y = col[active]
        levels, ids, counts = np.unique(y, return_inverse=True, return_counts=True)
        if not len(y):
            raise ValueError("Unobserved target")
        if j in cats or len(levels) <= 10:
            # Keep all class indicators. Ridge makes their redundancy harmless.
            if len(levels) > 64:
                raise ValueError("Class budget")
            prior = counts / len(y)
            scale = np.maximum(0.12, np.sqrt(prior * (1 - prior)))
            z = (np.eye(len(levels))[ids] - prior) / scale
            layout.append((levels, prior, scale))
        else:
            ranks = (counts.cumsum() - 0.5 * counts) / len(y)
            z = ndtri(ranks[ids])[:, None]
            layout.append((levels, ranks, None))
        block = np.full((len(col), z.shape[1]), np.nan)
        block[active] = z
        pieces.append(block)
    return np.column_stack(pieces), layout


def gaussian(z, device="cuda"):
    if device == "cpu":
        seen = np.isfinite(z).astype(float)
        values = np.nan_to_num(z)
        cov = (values.T @ values) / (seen.T @ seen + 20)
        eig, basis = np.linalg.eigh(cov)
        cov = (basis * eig.clip(min=0.08)) @ basis.T
        for _ in range(3):
            mu, uncertainty = posterior(z, cov, return_cov=True)
            cov = (mu.T @ mu + uncertainty) / len(z)
            cov = 0.48 * (cov + cov.T) + 0.04 * np.eye(len(cov))
        mu, rel = posterior(z, cov)
        return mu, rel * np.diag(cov)
    import torch

    masks, idx, counts = np.unique(np.isfinite(z), axis=0, return_inverse=True, return_counts=True)
    flags = torch.as_tensor(masks, device=device, dtype=torch.float32)
    ids = torch.as_tensor(idx, device=device, dtype=torch.long)
    freq = torch.as_tensor(counts, device=device, dtype=torch.float32)
    eye = torch.eye(z.shape[1], device=device)
    seen = flags[ids]
    values = torch.as_tensor(np.nan_to_num(z), device=device, dtype=torch.float32)
    cov = (values.T @ values) / (seen.T @ seen + 20)
    eig, basis = torch.linalg.eigh(cov)
    cov = (basis * eig.clamp_min(0.08)) @ basis.T
    for step in range(4):
        cross = cov[None, :, :] * flags[:, None, :]
        observed = cross * flags[:, :, None] + eye[None, :, :] * (1 - flags)[:, :, None]
        chol, info = torch.linalg.cholesky_ex(observed)
        if info.any():
            raise ValueError("Invalid covariance")
        weights = torch.cholesky_solve(cross.transpose(1, 2), chol)
        mu = torch.bmm(values[:, None, :], weights[ids]).squeeze(1)
        if step < 3:
            reduction = (freq[:, None, None] * cross).transpose(0, 1).reshape(
                len(cov), -1
            ) @ weights.reshape(-1, len(cov))
            cov = (mu.T @ mu - reduction) / len(z) + cov
            cov = 0.48 * (cov + cov.T) + 0.04 * eye
    var = (cov.diag() - (cross * weights.transpose(1, 2)).sum(2)).clamp_min(0)
    return mu.cpu().numpy(), var[ids].cpu().numpy()


def estimate(run, x, cats, device="cuda"):
    from scipy.special import ndtr

    start = time.perf_counter()
    raw = x.to_numpy(float)
    if len(raw) > 2048 or raw.shape[1] > 32:
        raise ValueError("Small-table experiment only")
    z, layout = design(raw, cats)
    if z.shape[1] > 160:
        raise ValueError("Latent width")
    # Fit on the transductive table. No class indicator of a missing
    # target is observed, including the negative indicators.
    mu, variance = gaussian(z, device)
    run.fit += time.perf_counter() - start
    grid, weights = np.polynomial.hermite.hermgauss(24)
    result = {}
    offset = 0
    for j, (levels, values, scale) in enumerate(layout):
        absent = ~np.isfinite(raw[:, j])
        if scale is not None:
            width = len(values)
            p = values + mu[absent, offset : offset + width] * scale
            p = np.maximum(p, 0.02 * values)
            result[j] = p / p.sum(1, keepdims=True)
        else:
            width = 1
            var = variance[absent, offset]
            samples = mu[absent, offset, None] + np.sqrt(2 * var[:, None]) * grid
            result[j] = np.interp(ndtr(samples), values, levels) @ (weights / np.sqrt(np.pi))
        offset += width
    return result
