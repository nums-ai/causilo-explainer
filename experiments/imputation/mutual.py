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


def guarded(x, cats, base, device="cuda", *, alternatives=None, stats=None):
    """Require broad corroboration before pooling compatible donors."""
    import torch

    from .repeated import concordance

    if stats is None:
        stats = concordance(x, device)
    evidence, matches, misses = stats
    correct = total = 0
    coverage = []
    for j, c in enumerate(x):
        v = x[c].to_numpy(float)
        partner, active = pairs(*stats, torch.as_tensor(v, device=device), np.log(len(x)) + 1.5)
        checks = active & np.isfinite(v) & np.isfinite(v[partner]) & (np.arange(len(x)) < partner)
        correct += int((v[checks] == v[partner[checks]]).sum())
        total += int(checks.sum())
        coverage.append(checks.sum() >= 10)
    outputs = {k: base.copy() for k in ("direct", "blend", "veto")}
    if alternatives is not None:
        outputs = {k: v.copy() for k, v in alternatives.items()}
    info = dict(pair_checks=total, pair_agreement=correct / max(1, total), adjusted_cells=0)
    if np.mean(coverage) < 0.75 or correct < 0.9 * total:
        return outputs, info
    # A missing target contributes no agreement or disagreement. Permit
    # multiple compatible donors, but discount competing observations.
    weights = (evidence - np.log(len(x)) - 1.5).clamp(-30, 25).exp()
    weights.masked_fill_((matches < 2) | (misses != 0), 0)
    for j, c in enumerate(x):
        v = x[c].to_numpy(float)
        seen = np.isfinite(v)
        if seen.all() or not seen.any():
            continue
        levels, codes = np.unique(v[seen], return_inverse=True)
        response = np.eye(len(levels))[codes] if j in cats else v[seen, None]
        w = weights[torch.as_tensor(~seen, device=device)][:, torch.as_tensor(seen, device=device)]
        mass = w.sum(1)
        p = (
            (
                (w @ torch.as_tensor(response, device=device, dtype=w.dtype))
                / mass[:, None].clamp_min(1e-20)
            )
            .cpu()
            .numpy()
        )
        strength = (mass / (1 + mass)).cpu().numpy()
        current = base[~seen, j]
        info["adjusted_cells"] += int((strength > 0.5).sum())
        if alternatives is not None:
            for out in outputs.values():
                if j in cats:
                    out[~seen, j] = np.where(
                        strength * p.max(1) > 0.5, levels[p.argmax(axis=1)], out[~seen, j]
                    )
                else:
                    out[~seen, j] += strength * (p[:, 0] - out[~seen, j])
        elif j in cats:
            guess = levels[p.argmax(axis=1)]
            for k, cut in [("direct", 0.5), ("blend", 0.35), ("veto", 0.75)]:
                outputs[k][~seen, j] = np.where(strength * p.max(1) > cut, guess, current)
        else:
            diff = p[:, 0] - current
            outputs["direct"][~seen, j] = current + strength * diff
            outputs["blend"][~seen, j] = current + 0.7 * strength * diff
            outputs["veto"][~seen, j] = current + strength * diff / (
                1 + (diff / max(1e-8, v[seen].std())) ** 2
            )
    return outputs, info
