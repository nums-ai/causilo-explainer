"""Constrain posterior mass when observed design cells are almost unique."""

import numpy as np
import pandas as pd


def sites(x, cats):
    """Detect repeated experimental units with an almost non-repeating factor."""
    result = {}
    for j, c in enumerate(x):
        if j in cats or not 11 <= x[c].nunique() <= 64 or not x[c].hasnans:
            continue
        observed = x[c].notna().to_numpy()
        levels, codes = np.unique(x.loc[observed, c], return_inverse=True)
        best = 0.0
        for i, key in enumerate(x):
            if i == j or not 3 <= x[key].nunique() <= len(x) / 3:
                continue
            anchors, labels = pd.factorize(x[key])
            index = anchors[observed]
            valid = index >= 0
            count = valid.sum()
            k = len(levels)
            density = count / (len(labels) * k)
            if count < max(100, 3 * len(labels)) or density < 0.08 or density <= best:
                continue
            pairs = np.bincount(index[valid] * k + codes[valid], minlength=len(labels) * k)
            if np.count_nonzero(pairs) < 0.96 * count:
                continue
            result[j] = levels, anchors[~observed], pairs.reshape(-1, k)
            best = density
    return result


def allocate(p, groups, counts):
    """Fit soft capacity constraints jointly, allowing occasional replication."""
    if p.shape != (len(groups), counts.shape[1]) or not np.isfinite(p).all() or (p < 0).any():
        raise ValueError("Invalid probability matrix")
    out = p.copy()
    for g in np.unique(groups[groups >= 0]):
        rows = groups == g
        occupied = counts[g] > 0
        if not occupied.any() or occupied.all():
            continue
        scores = p[rows].astype(float) + 1e-5
        scores[:, occupied] *= 0.025
        # Normalize row sums while penalizing column sums above one.
        # Cap the penalty if a group has more queries than free sites.
        scores /= scores.sum(1, keepdims=True)
        factor = np.ones(p.shape[1])
        for _ in range(12):
            mass = scores * factor
            mass /= mass.sum(1, keepdims=True)
            factor = np.clip(factor / mass.sum(0).clip(min=1e-6), 0.025, 1)
        out[rows] = mass
    return out


def auxiliary(x, cats, transport=False, widths=False):
    import torch

    from .common import Run
    from .companion import impute

    run = Run()
    torch.cuda.reset_peak_memory_stats()
    distributions = {} if transport else None
    scales = {} if widths else None
    peer = impute(run, x, cats, distributions=distributions, scales=scales)
    torch.cuda.synchronize()
    return peer, distributions, scales, run.calls, run.fit, torch.cuda.max_memory_allocated()


def combine(
    run,
    x,
    cats,
    cache,
    executor,
    *,
    transport=False,
    weak=False,
    rare=False,
    exclude=False,
    widths=False,
    compact=False,
    duel=False,
    ordinal=False,
    lean=False,
    kernel=False,
    normalized=False,
    risk_cap=False,
    cap64=False,
    modules=False,
    focused=False,
    probit=False,
    marginal=False,
    readout=False,
    differences=False,
    bands=False,
    lift=False,
    partition=False,
    envelope=False,
):
    from .companion import pool
    from .mutual import guarded
    from .reconcile import bucket_means, estimate
    from .support import posterior

    cap64 = (
        cap64
        or focused
        or modules
        or marginal
        or envelope
        or readout
        or differences
        or bands
        or lift
        or partition
    )
    risk_cap = risk_cap or cap64
    lean = lean or kernel or normalized or risk_cap or probit
    compact = compact or duel or ordinal or lean
    future = executor.submit(auxiliary, x, cats, transport, widths or compact)
    partitions = sites(x, cats)
    samples = {}
    coarse = {}
    extra = {} if rare else None
    cuts = {} if ordinal else None
    heads = {} if focused else None
    primary = estimate(
        run,
        x,
        cats,
        cache,
        samples=samples,
        coarse_outputs=coarse,
        rare=extra,
        cuts=cuts,
        heads=heads,
        differences=differences,
        lift=lift,
    )
    stats = None
    if lean:
        from .repeated import concordance

        stats = concordance(x, "cuda")
    peer, distributions, scales, calls, fit, peak = future.result()
    run.calls += calls
    run.fit += fit
    names = ("precise",) if compact else ("fine", "combined", "assigned", "split")
    variants = {k: primary["half"].copy() for k in names}
    tilts = {"original": 0.0, "shared": 0.25, "common": 0.5, "strong": 0.75}
    if transport:
        variants = {k: primary["half"].copy() for k in tilts}
    for j, b in peer.items():
        seen = x.iloc[:, j].notna().to_numpy()
        obs = x.iloc[seen, j].to_numpy(float)
        levels = np.unique(obs)
        if len(levels) == 1:
            continue
        if j not in samples:
            raise ValueError("Missing primary forecast")
        a = samples[j]
        if j in cats or len(levels) <= 10:
            p = pool(a, b, "geometric")
            p /= p.sum(1, keepdims=True)
            for k, out in variants.items():
                weights = p
                if transport and j in cats:
                    prior = np.unique(obs, return_counts=True)[1] / len(obs)
                    exponent = {"original": 0.0, "shared": -0.075, "common": 0.075, "strong": 0.15}[k]
                    weights = p * prior**exponent
                out[~seen, j] = levels[weights.argmax(1)] if j in cats else weights @ levels
            continue
        if compact:
            from .precision import precise_mean

            raw = primary["half"][~seen, j]
            width = (a[:, 47] - a[:, 15]) / obs.std()
            variants["precise"][~seen, j] = precise_mean(raw, b, width, scales[j] / obs.std(), obs.std())
            if j in partitions:
                support, groups, counts = partitions[j]
                value = allocate(posterior(a, support, None, None), groups, counts) @ support
                use = groups >= 0
                rows = np.flatnonzero(~seen)[use]
                variants["precise"][rows, j] = 0.5 * (value[use] + variants["precise"][rows, j])
            continue
        adjusted = {}
        if transport and j in coarse:
            edges, prob = coarse[j]
            adjusted = bucket_means(distributions[j], levels, edges, prob, tilts)
            adjusted["original"] = b
        for k, out in variants.items():
            ref = primary["base" if k == "fine" else "half"][~seen, j]
            out[~seen, j] = pool(ref, adjusted.get(k, b), "geometric", obs.std())
        if j in partitions:
            support, groups, counts = partitions[j]
            p = posterior(a, support, None, None)
            value = allocate(p, groups, counts) @ support
            use = groups >= 0
            rows = np.flatnonzero(~seen)[use]
            if transport:
                for out in variants.values():
                    out[rows, j] = 0.5 * (value[use] + out[rows, j])
            else:
                variants["assigned"][rows, j] = value[use]
                variants["split"][rows, j] = 0.5 * (value[use] + variants["combined"][rows, j])
    if compact:
        diagnostics = {}
        baseline = variants["precise"]
        if normalized or risk_cap:
            from .normalized_risk import correct

            variants, diagnostics = correct(
                x, cats, baseline, samples, peer, capped=risk_cap, only64=cap64
            )
        if envelope:
            from .envelope import adjust as project_support

            variants, diagnostics = project_support(x, cats, samples, variants["cap64"])
        if readout:
            from .readout import reconstruct as embedded

            variants, diagnostics = embedded(run, x, cats, variants["cap64"], samples, peer)
        if marginal:
            from .marginal_tree import reconstruct as tree_predictions

            variants, diagnostics = tree_predictions(x, cats, variants["cap64"], samples, peer)
        if focused:
            from .probit import apply_heads

            diagnostics.update(apply_heads(x, variants["cap64"], samples, peer, heads))
            variants = {"focused": variants["cap64"]}
        if probit:
            from .probit import reconstruct

            variants, diagnostics = reconstruct(run, x, cats, cache, baseline, samples, peer)
        if kernel:
            from .masked_kernel import reconstruct

            variants, diagnostics = reconstruct(x, cats, baseline, samples, peer)
        if ordinal:
            from .reconcile import ordinal_mean

            variants = {name: baseline.copy() for name in ("original", "light", "half", "replace")}
            for j, (levels, probs) in cuts.items():
                rows = x.iloc[:, j].isna().to_numpy()
                delta = ordinal_mean(levels, probs) - baseline[rows, j]
                for k, w in (("light", 0.25), ("half", 0.5), ("replace", 1.0)):
                    variants[k][rows, j] += w * delta
            diagnostics["thresholds"] = sum(len(v) - 1 for v, _ in cuts.values())
        if duel:
            from .duel import refine

            variants, diagnostics = refine(run, x, cats, cache, baseline, samples, peer)
        outputs, info = guarded(x, cats, baseline, alternatives=variants, stats=stats)
        if partition:
            from .partition_peer import reconstruct as partitioned

            outputs, diagnostics["local_rows"] = partitioned(
                run, x, cats, outputs["cap64"], samples, peer
            )
        if bands:
            from .bands import refine as fit_bands

            outputs, diagnostics["assigned"] = fit_bands(outputs["cap64"], partitions, samples, x)
        if modules:
            from .modules import discover, refine

            suggestions = discover(x, stats)
            diagnostics["copied"] = sum(len(i) for i, _ in suggestions.values())
            outputs = refine(outputs["cap64"], suggestions)
        return outputs, dict(**info, **diagnostics, peer_peak=peak, grids=len(partitions))
    if widths:
        from .precision import combine as precision

        baseline = variants["split"]
        corrected = {k: baseline.copy() for k in ("original", "precise", "middle", "primary")}
        for j, span in scales.items():
            v = x.iloc[:, j].to_numpy(float)
            rows = np.isnan(v)
            spread = np.nanstd(v)
            a = samples[j]
            u = (a[:, 47] - a[:, 15]) / spread
            mean = primary["half"][rows, j]
            estimate = precision(mean, peer[j], u, span / spread, spread)["precise"]
            attenuation = np.ones(len(mean))
            if j in partitions:
                attenuation[partitions[j][1] >= 0] = 0.5
            delta = estimate - variants["combined"][rows, j]
            corrected["precise"][rows, j] += attenuation * delta
            corrected["middle"][rows, j] += 0.5 * attenuation * delta
            corrected["primary"][rows, j] += attenuation * (mean - variants["combined"][rows, j])
        variants = corrected
    if exclude:
        from .exclusion import adjust, evidence

        variants = {k: variants["split"].copy() for k in ("original", "light", "half", "strong")}
        for j in cats:
            if j not in samples:
                continue
            c = x.columns[j]
            z = x.drop(columns=c)
            seen = x[c].notna()
            obs = x.loc[seen, c].to_numpy(float)
            p = pool(samples[j], peer[j], "geometric")
            signal = evidence(z.loc[seen], z.loc[~seen], obs)
            for name, w in (("light", 0.3), ("half", 0.7), ("strong", 1.5)):
                variants[name][~seen.to_numpy(), j] = np.unique(obs)[adjust(p, signal, w).argmax(1)]
    if rare:
        variants = tails(variants["split"], x, samples, peer, extra)
    if weak:
        variants = weak_evidence(x, cats, variants, samples, peer)
    outputs, info = guarded(
        x,
        cats,
        variants["original" if transport or weak or rare or exclude or widths else "combined"],
        alternatives=variants,
    )
    return outputs, dict(**info, peer_peak=peak, grids=len(partitions), rare=len(extra or {}))


def weak_evidence(x, cats, variants, samples, peer):
    """Shrink uncertain cells toward an observed marginal without extra inference."""
    from .companion import pool

    base = variants["split"]
    outputs = {name: base.copy() for name in ("original", "sparse", "variance", "joint")}
    visible = x.notna().to_numpy().sum(1)
    for j, b in peer.items():
        seen = x.iloc[:, j].notna().to_numpy()
        if j not in samples:
            continue
        obs = x.iloc[seen, j].to_numpy(float)
        levels, counts = np.unique(obs, return_counts=True)
        a = samples[j]
        relative = visible[~seen] / max(1.0, np.mean(visible[seen] - 1))
        sparse = np.clip(1 - relative, 0, 1) ** 2
        if j in cats or len(levels) <= 10:
            prior = counts / counts.sum()
            p = pool(a, b, "geometric")
            p /= p.sum(1, keepdims=True)
            noise = 1 - (p**2).sum(1)
            total = 1 - (prior**2).sum()
            signal = ((p - prior) ** 2).sum(1).mean()
        else:
            p = base[~seen, j]
            prior = obs.mean()
            noise = np.var(a.clip(obs.min(), obs.max()), axis=1)
            total = obs.var()
            signal = np.mean((p - prior) ** 2)
        # Excess predictive variance over the training marginal is evidence
        # of noise in the fitted means. Retain at least half the prediction.
        mismatch = max(0, signal + noise.mean() - total) / (signal + 0.05 * total + 1e-12)
        variance = np.minimum(0.5, mismatch * noise / (total + 1e-12))
        for key, w in (
            ("sparse", sparse),
            ("variance", variance),
            ("joint", np.maximum(sparse, variance)),
        ):
            weight = np.where(visible[~seen] == 0, 1.0, w)
            if p.ndim == 2:
                corrected = p + weight[:, None] * (prior - p)
                out = levels[corrected.argmax(1)] if j in cats else corrected @ levels
            else:
                out = p + weight * (prior - p)
            outputs[key][~seen, j] = out
    return outputs


def rare_edges(obs):
    """Isolate the long tail when a small fraction carries much of the variance."""
    z = np.sort(obs)
    sq = (z - z.mean()) ** 2
    n = max(3, len(z) // 20)
    if len(z) < 150 or sq.sum() == 0 or max(sq[:n].sum(), sq[-n:].sum()) < 0.4 * sq.sum():
        return None
    # Split the longer tail in percentile space at values with adequate support.
    fractions = np.array([0.5, 0.8, 0.9, 0.95, 0.98, 0.99])
    if sq[:n].sum() > sq[-n:].sum():
        fractions = 1 - fractions[::-1]
    indices = np.searchsorted(z, np.quantile(z, fractions), side="right")
    ix = np.unique(indices[(indices >= 3) & (indices <= len(z) - 3)])
    ix = ix[np.diff(np.r_[0, ix]) >= 3]
    if not len(ix):
        return None
    return (z[ix - 1] + z[ix]) / 2


def tails(base, x, samples, peer, extra):
    from .companion import pool
    from .reconcile import integrate, restore

    output = {k: base.copy() for k in ("original", "tilt", "restore", "blend")}
    for j, (edges, prob) in extra.items():
        v = x.iloc[:, j].to_numpy(float)
        seen = np.isfinite(v)
        obs = v[seen]
        codes = np.searchsorted(edges, obs)
        centers = np.bincount(codes, weights=obs) / np.bincount(codes)
        a = samples[j].clip(obs.min(), obs.max())
        for name, pred in [
            ("tilt", integrate(a, edges, prob, 0.5)),
            ("restore", restore(a, edges, prob, centers)),
        ]:
            alt = pool(pred, peer[j], "geometric", obs.std())
            output[name][~seen, j] = 0.5 * (alt + base[~seen, j])
        output["blend"][~seen, j] = 0.5 * (output["tilt"][~seen, j] + output["restore"][~seen, j])
    return output
