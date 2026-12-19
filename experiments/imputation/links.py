"""Estimate reliability of matching records by withholding observed cells."""

import numpy as np


def refine(table, base, cats, device="cpu"):
    import torch

    x = torch.as_tensor(table, dtype=torch.float64, device=device)
    present = x.isfinite()
    n, width = x.shape

    # Each component is independent of all the other columns. Remove the
    # target component for both leave-one-out calibration and inference.
    def component(j):
        v = x[:, j]
        ok = present[:, j]
        _, inv, count = torch.unique(v[ok], return_inverse=True, return_counts=True)
        surprise = torch.zeros_like(v)
        surprise[ok] = (100 * torch.log(ok.sum() / count[inv]).clamp(max=5)).round().double()
        shared = ok[:, None] & ok[None, :]
        equal = v[:, None] == v[None, :]
        return equal * surprise[:, None], shared & ~equal, equal

    info = torch.zeros((n, n), device=device)
    conflicts = torch.zeros_like(info, dtype=torch.int16)
    matches = torch.zeros_like(conflicts)
    for j in range(width):
        evidence, bad, good = component(j)
        info += evidence
        conflicts += bad
        matches += good
    info.fill_diagonal_(-torch.inf)
    outputs = {k: base.copy() for k in ("exact_link", "near_link", "soft_link")}
    for j in range(width):
        evidence, bad, good = component(j)
        # Rounding prevents target-dependent floating point noise breaking ties.
        scores = (info - evidence) / 100
        mismatch = conflicts - bad.short()
        eligible = (matches - good.short() >= 2) & present[None, :, j]
        target = table[:, j]
        observed = np.isfinite(target)
        if not observed.any() or observed.all():
            continue
        scale = np.std(target[observed])
        if not scale:
            continue
        for slack in (0, 1):
            affinity = (scores - 5 * mismatch.float()).masked_fill(
                ~eligible | (mismatch > slack), -torch.inf
            )
            best = affinity.amax(dim=1)
            peers = (affinity == best[:, None]) & best.isfinite()[:, None]
            values = x[:, j][None, :].expand_as(affinity)
            lower = values.masked_fill(~peers, torch.inf).amin(dim=1)
            upper = values.masked_fill(~peers, -torch.inf).amax(dim=1)
            candidate = lower.masked_fill(lower != upper, torch.nan).cpu().numpy()
            strength = best.cpu().numpy()
            for low, high in ((7, 12), (12, 18), (18, np.inf)):
                valid = (strength >= low) & (strength < high) & np.isfinite(candidate)
                test = valid & ~observed
                check = valid & observed
                if check.sum() < 12 or not test.any():
                    continue
                if j in cats:
                    correct = (candidate[check] == target[check]).mean()
                    if correct >= 0.90:
                        outputs["near_link" if slack else "exact_link"][test, j] = candidate[test]
                    if not slack and correct >= 0.80:
                        outputs["soft_link"][test, j] = candidate[test]
                else:
                    err = np.sqrt(np.mean(((candidate[check] - target[check]) / scale) ** 2))
                    if err < 0.2:
                        outputs["near_link" if slack else "exact_link"][test, j] = candidate[test]
                    if not slack:
                        weight = np.clip(1 - err / 0.5, 0, 1)
                        outputs["soft_link"][test, j] += weight * (candidate[test] - base[test, j])
    return outputs
