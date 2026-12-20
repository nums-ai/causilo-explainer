"""Calibrate agreement between repeated measurements on disjoint donor and check rows."""

import os

import numpy as np


def correction(table, cats, base, device=None):
    import torch

    device = device or os.environ.get("IMPUTE_DEVICE", "cuda")
    n, width = table.shape
    if n > 2048 or width > 32:
        raise ValueError("Small-table calibration only")
    # Each row can act as a donor once, never for its own calibration prediction.
    rng = np.random.default_rng(92)
    x = torch.as_tensor(table, dtype=torch.float64, device=device)
    seen = x.isfinite()
    output = {k: base.copy() for k in ("strict", "soft", "pool")}
    totals = np.zeros_like(table)
    mass = np.zeros_like(table)
    high = np.zeros_like(table)
    for donors in np.array_split(rng.permutation(n), 2):
        z = x[donors]
        visible = seen[:, None, :] & seen[donors][None, :, :]
        same = x[:, None, :] == z[None, :, :]
        # Two categorical events per feature, equal or different.
        events = torch.cat((same, visible & ~same), dim=2).float()
        training = events[donors]
        training[torch.arange(len(donors)), torch.arange(len(donors))] = 0
        design = training.reshape(-1, 2 * width)
        counts = design.T @ design
        # Compare the odds of an agreement on another column conditional
        # on equality versus inequality of the target in donor rows.
        pos = counts[:width, :width]
        neg = counts[width:, :width]
        a = (pos + 1) / (pos + counts[:width, width:] + 2)
        b = (neg + 1) / (neg + counts[width:, width:] + 2)
        weights = torch.cat(((a / b).log(), ((1 - a) / (1 - b)).log()), dim=1)
        weights[:, :width].fill_diagonal_(0)
        weights[:, width:].fill_diagonal_(0)
        weights[torch.diagonal(pos) < 20] = 0
        # For every target simultaneously, ignore that target's own evidence.
        logits = events @ weights.T
        logits.masked_fill_(~seen[donors][None, :, :], -torch.inf)
        peak, idx = logits.max(1)
        predicted = z.gather(0, idx).cpu().numpy()
        score = peak.cpu().numpy()
        check = np.ones(n, bool)
        check[donors] = False
        for j in range(width):
            observed = np.isfinite(table[:, j])
            if observed.all() or not observed.any():
                continue
            scale = table[observed, j].std()
            if not scale:
                continue
            for lo, hi in ((2, 5), (5, 9), (9, 15), (15, np.inf)):
                bucket = (score[:, j] >= lo) & (score[:, j] < hi)
                val = check & bucket & observed
                test = bucket & ~observed
                if val.sum() < 10 or not test.any():
                    continue
                v = predicted[val, j]
                y = table[val, j]
                if j in cats:
                    quality = (v == y).mean()
                    weight = np.clip((quality - 0.72) / 0.25, 0, 1)
                else:
                    rmse = np.mean(((v - y) / scale) ** 2) ** 0.5
                    weight = np.clip(1 - rmse / 0.45, 0, 1)
                if weight <= 0:
                    continue
                p = predicted[test, j]
                totals[test, j] += weight * p
                mass[test, j] += weight
                take = test & (high[:, j] < weight)
                high[take, j] = weight
                if weight >= 0.8:
                    output["strict"][take, j] = predicted[take, j]
                if j in cats:
                    if weight > 0.4:
                        output["soft"][take, j] = predicted[take, j]
                else:
                    output["soft"][take, j] = base[take, j] + weight * (
                        predicted[take, j] - base[take, j]
                    )
    output["pool"][:] = output["soft"]
    for j in range(width):
        if j not in cats:
            output["pool"][:, j] = (base[:, j] + totals[:, j]) / (1 + mass[:, j])
    return output
