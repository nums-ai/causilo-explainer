"""Combine observed-only Causilo and a single TabSil conditional per target."""

import time
from functools import lru_cache

import numpy as np
import pandas as pd


@lru_cache(maxsize=1)
def weights():
    from tabsil import from_pretrained

    return from_pretrained("aiden-jeon/tabsil-1-5", revision="v1.5")


def mass(dist, levels):
    if hasattr(dist, "proba"):
        if not np.array_equal(dist.classes, levels):
            raise ValueError("Inconsistent support")
        p = np.asarray(dist.proba, dtype=float)
    else:
        mids = (dist.borders[1:] + dist.borders[:-1]) / 2
        idx = np.searchsorted(levels[:-1] * 0.5 + levels[1:] * 0.5, mids)
        p = np.zeros((len(dist.log_probs), len(levels)))
        np.add.at(p.T, idx, np.exp(dist.log_probs).T)
    if not np.isfinite(p).all() or (p < 0).any() or (p.sum(1) <= 0).any():
        raise ValueError("Invalid class probabilities")
    return p / p.sum(1, keepdims=True)


def impute(run, x, cats, *, scales=None, distributions=None):
    from tabsil.tasks.unsupervised import TabSilUnsupervised

    table = x.to_numpy(float)
    vocab = [np.unique(col[np.isfinite(col)]) for col in table.T]
    discrete = [j for j, levels in enumerate(vocab) if j in cats or len(levels) <= 10]
    start = time.perf_counter()
    est = TabSilUnsupervised(
        *weights(), categorical_features=discrete, n_estimators=1, device="cuda", random_state=42
    ).fit(table)
    run.fit += time.perf_counter() - start
    peer = {}
    for j, (rows, dist) in est.missing_conditionals(table).items():
        if not np.array_equal(rows, np.flatnonzero(np.isnan(table[:, j]))):
            raise ValueError("Row alignment")
        run.calls += 1
        levels = vocab[j]
        if distributions is not None and j not in discrete:
            distributions[j] = dist
        if scales is not None and j not in discrete:
            from tabsil.models.quantile_distribution import bucket_quantiles

            lo, hi = bucket_quantiles(dist.log_probs, dist.borders, [0.25, 0.75]).T
            scales[j] = hi - lo
        peer[j] = mass(dist, levels) if j in discrete else dist.mean.clip(levels.min(), levels.max())
    return peer


def arrays(x, q):
    if not x.columns.equals(q.columns):
        raise ValueError("Unaligned columns")
    a, b, cats = [], [], []
    for j, c in enumerate(x):
        if pd.api.types.is_numeric_dtype(x[c]):
            a.append(x[c].to_numpy(float))
            b.append(q[c].to_numpy(float))
        else:
            levels = pd.Index(x[c].dropna().unique())
            cats.append(j)
            for frame, dest in [(x, a), (q, b)]:
                idx = levels.get_indexer(frame[c])
                dest.append(np.where(idx < 0, np.nan, idx))
    return np.column_stack(a), np.column_stack(b), cats


def supervised(run, x, q, y, metric, *, members=1):
    from tabsil import TabSilClassifier, TabSilRegressor

    from .rq2 import aligned_probabilities

    start = time.perf_counter()
    a, b, cats = arrays(x, q)
    model, borders = weights()
    opts = dict(n_estimators=members, device="cuda", random_state=42, categorical_features_indices=cats)
    reg = metric == "rmse"
    estimator = TabSilRegressor(model, borders, **opts) if reg else TabSilClassifier(model, **opts)
    estimator.fit(a, y.to_numpy())
    run.fit += time.perf_counter() - start
    run.calls += 1
    if reg:
        return estimator.predict(b).reshape(-1)
    p = aligned_probabilities(pd.DataFrame(estimator.predict_proba(b), columns=estimator.classes_), y)
    return p / p.sum(axis=1, keepdims=True)


def evaluate(run, x, q, y, metric):
    from .latent_down import reference
    from .shortcut import route

    base = reference(run, x, q, y, metric)
    active = route(x.isna(), q.isna())[0] == "native" and len(x) <= 8192 and x.shape[1] <= 64
    start = time.perf_counter()
    peer = supervised(run, x, q, y, metric) if active else base
    outputs = {
        k: (1 - w) * base + w * peer
        for k, w in [("router", 0.0), ("light", 0.2), ("equal", 0.5), ("peer", 1.0)]
    }
    return outputs, dict(active=active, extra_seconds=time.perf_counter() - start)


def pool(a, b, rule, spread=None):
    """Bound the influence of conflicting peer predictions without query fitting."""
    if rule == "control":
        return a
    if rule == "fixed":
        return a + 0.25 * (b - a)
    if spread is not None:
        distance = (b - a) / max(1e-12, spread)
        w = 0.40 / (1 + (distance / 0.35) ** 2)
        return a + w * (b - a)
    # Total variation discounts conflicting posteriors. The alternative
    # geometric pool penalizes classes unsupported by either member.
    if rule == "geometric":
        return np.maximum(a, 1e-12) ** 0.65 * np.maximum(b, 1e-12) ** 0.35
    tv = 0.5 * np.abs(a - b).sum(1, keepdims=True)
    return a + (0.40 / (1 + (tv / 0.25) ** 2)) * (b - a)


def dual(run, x, q, y, metric, *, thin=False):
    """Split the budget between native context and a mask-aware second model."""
    from .latent_down import reference
    from .shortcut import route
    from .specialist import predict
    from .tilt import alignment, augment

    missing = q.isna()
    action, _ = route(x.isna(), missing)
    active = action != "project" and len(x) <= 8192 and x.shape[1] <= 64 and missing.to_numpy().any()
    if not active:
        base = reference(run, x, q, y, metric)
        peer = base
        strength = 0.0
    else:
        base = predict(run, x, q, y, metric, adapt=False)[0]
        strength = 0.0
        a, u = x, y
        if thin and action == "half":
            a, strength = thin_context(x, missing)
        elif action == "half":
            strength = 3 * min(1.0, max(0.0, (alignment(x, missing) - 1) / 2))
            a, u = augment(x, y, missing, strength)
        peer = supervised(run, a, q, u, metric, members=1 if thin else 2)
    outputs = {
        k: (1 - w) * base + w * peer
        for k, w in [
            ("base", 0.0),
            ("light", 0.25),
            ("equal", 0.5),
            ("asymmetric", 0.75 if action == "half" else 0.5),
            ("peer", 1.0),
        ]
    }
    return outputs, dict(active=bool(active), action=action, strength=strength)


def thin_context(x, missing):
    """Apply calibrated query gaps to one third of the rows without duplicating labels."""
    from .batch_policy import resample
    from .tilt import alignment, reorder

    if not missing.columns.equals(x.columns):
        raise ValueError("Misaligned masks")
    strength = 3 * min(1.0, max(0.0, (alignment(x, missing) - 1) / 2))
    selected = np.random.default_rng(86).permutation(len(x)) % 3 == 0
    subset = x.iloc[selected]
    extra = resample(subset, missing.to_numpy(), 42, True)
    changed = reorder(subset, extra, strength)
    gaps = np.zeros(x.shape, dtype=bool)
    gaps[selected] = changed.isna().to_numpy()
    return x.mask(gaps), strength


def reliability(a, b, prior, rule, spread=None):
    """Batch sensitivity treating the two branches as noisy posterior estimates."""
    ref = pool(a, b, "geometric", spread)
    if spread is None:
        ref = ref / ref.sum(axis=1, keepdims=True)
    if rule == "geometric":
        return ref
    u = a - a.mean(axis=0)
    v = b - b.mean(axis=0)
    signal = np.maximum((u * v).mean(axis=0), 0)
    noise = 0.25 * ((a - b) ** 2).mean(axis=0)
    scale = prior * (1 - prior) if spread is None else spread**2
    floor = scale / max(len(a), 20) + 1e-12
    shrink = noise / (noise + signal + floor)
    if rule == "tempered":
        shrink *= 0.5
    if rule == "common" and spread is None:
        shrink = noise.sum() / (noise + signal + floor).sum()
    result = ref + shrink * (prior - ref)
    if spread is None:
        result /= result.sum(axis=1, keepdims=True)
    return result
