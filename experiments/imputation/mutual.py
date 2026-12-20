"""Use reciprocal unique compatible rows only after observed-pair checks."""

import numpy as np


def pairs(evidence, matches, misses, values, floor):
    import torch

    observed = values.isfinite()
    # Remove the complete contribution of this target for observed and
    # missing rows alike, including both agreement and disagreement.
    paired = observed[:, None] & observed[None, :]
    same = paired & (values[:, None] == values[None, :])
    weight = (observed.sum() / same.sum(1).clamp_min(1)).log().clamp(0, 5)
    score = evidence - same * weight[:, None]
    valid = (misses == (paired & ~same).float()) & (matches - same.float() >= 2)
    score.masked_fill_(~valid, -torch.inf)
    score.fill_diagonal_(-torch.inf)
    best, idx = score.topk(2, dim=1)
    partner = idx[:, 0]
    unique = (best[:, 0] >= floor) & (best[:, 0] - best[:, 1] > 0.25)
    ids = torch.arange(len(values), device=values.device)
    active = unique & unique[partner] & (partner[partner] == ids)
    return partner.cpu().numpy(), active.cpu().numpy()


def predict(x, cats, base, device="cuda"):
    import torch

    from .repeated import concordance

    stats = concordance(x, device)
    out = {k: base.copy() for k in ("verified", "strict", "nominal")}
    for j, c in enumerate(x):
        v = x[c].to_numpy(float)
        seen = np.isfinite(v)
        if seen.all() or not seen.any():
            continue
        partner, active = pairs(*stats, torch.as_tensor(v, device=device), np.log(len(x)) + 1.5)
        checks = active & seen & seen[partner] & (np.arange(len(x)) < partner)
        test = active & ~seen & seen[partner]
        if checks.sum() < 8 or not test.any():
            continue
        correct = (v[checks] == v[partner[checks]]).mean()
        error = np.mean((v[checks] - v[partner[checks]]) ** 2) ** 0.5 / max(1e-8, v[seen].std())
        if correct >= 0.90 or (j not in cats and error < 0.15):
            out["verified"][test, j] = v[partner[test]]
        if j in cats and correct >= 0.80:
            out["nominal"][test, j] = v[partner[test]]
        if correct >= 0.98 and checks.sum() >= 16:
            out["strict"][test, j] = v[partner[test]]
    return out
