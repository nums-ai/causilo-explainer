"""Categorical prediction from training-only rare-label evidence."""

import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd


def distributions(x, q, base, *, max_levels=32):
    """Estimate smoothed class probabilities from class-conditional mappings."""
    cats = list(x.select_dtypes(exclude="number"))
    n = len(x)
    vocab = {c: x[c].value_counts().index for c in cats}
    codes = {c: vocab[c].get_indexer(pd.concat([x[c], q[c]], ignore_index=True)) for c in cats}
    for c in x.select_dtypes(include="number"):
        a = x[c].dropna().to_numpy(float)
        if len(a) < 0.25 * n:
            continue
        v = np.concatenate([x[c], q[c]]).astype(float)
        cuts = np.unique(np.quantile(a, np.arange(1, 20) / 20))
        codes[c] = np.where(np.isfinite(v), np.searchsorted(cuts, v), -1)
    for c in cats:
        k = len(vocab[c])
        if not 3 <= k <= max_levels:
            continue
        rows = np.flatnonzero(q[c].isna())
        if not len(rows):
            continue
        y = codes[c][:n]
        keep = y >= 0
        labels = np.bincount(y[keep], minlength=k)
        prior = labels / labels.sum()
        signal = np.zeros((len(rows), k))
        best = 0
        hard = np.full(len(rows), -1)
        confidence = np.zeros(len(rows))
        for other, code in codes.items():
            if other == c:
                continue
            v = code[:n] + 1
            z = code[n + rows] + 1
            m = max(v.max(), z.max()) + 1
            if m * k > 400000:
                continue
            count = np.bincount(v[keep] * k + y[keep], minlength=m * k).reshape(m, k)
            # Estimate association by cross-pair agreement beyond chance.
            total = count.sum(1)
            possible = total * (total - 1)
            if not possible.sum():
                continue
            chance = prior @ prior
            agreement = (count * (count - 1)).sum() / possible.sum()
            strength = max(0, (agreement - chance) / max(1e-8, 1 - chance))
            if strength < 0.002:
                continue
            # Prefer near-deterministic evidence for sufficiently supported cells.
            best = max(best, strength)
            majority = count[z].argmax(1)
            prob = (count[z].max(1) + 0.5) / (total[z] + 1)
            certain = (prob > 0.985) & (prob > confidence) & (z > 0) & (strength > 0.65)
            confidence[certain] = prob[certain]
            hard[certain] = majority[certain]
            pp = (count[z] + 6 * prior) / (total[z, None] + 6)
            ratio = np.log(pp / prior)
            signal += np.minimum(1, np.sqrt(4 * strength)) * ratio
        default = vocab[c].get_indexer(base.iloc[rows][c])
        yield c, rows, vocab[c], signal, prior, default, hard, best


def adjust(x, q, base, stop, *, expanded=False):
    import xgboost as xgb

    rng = np.random.default_rng(42)
    cats = list(x.select_dtypes(exclude="number"))
    dense = list(
        x.select_dtypes(include="number").columns[
            x.select_dtypes(include="number").count() > 0.3 * len(x)
        ]
    )
    levels = {c: x[c].value_counts().index for c in cats}
    features = {}
    for c in cats + dense:
        v = pd.concat([x[c], q[c]], ignore_index=True)
        if c in cats:
            codes = levels[c].get_indexer(v)
            v = np.where(codes >= 0, codes, np.nan)
        features[c] = np.asarray(v, np.float32)
    evidence = {
        c: (sig, prior, default, hard, best)
        for c, _, _, sig, prior, default, hard, best in distributions(
            x, q, base, max_levels=64 if expanded else 32
        )
    }
    out = base.copy()
    count = 0
    for c in sorted(cats, key=lambda c: len(levels[c])):
        if (
            not 3 <= len(levels[c]) <= 32
            or c not in evidence
            or evidence[c][-1] > 0.85
            or time.perf_counter() > stop
        ):
            continue
        available = np.flatnonzero(x[c].notna())
        cap = 24576 if expanded else 16000
        if len(available) > cap:
            available = rng.choice(available, cap, replace=False)
        y, lev = pd.factorize(x[c].iloc[available], sort=True)
        if len(lev) < 2:
            continue
        test = np.flatnonzero(q[c].isna())
        if not len(test):
            continue
        z = np.column_stack([val for key, val in features.items() if key != c])
        m = xgb.XGBClassifier(
            n_estimators=38 if expanded else 30,
            max_depth=5,
            n_jobs=3,
            learning_rate=0.2,
            colsample_bytree=0.85 if expanded else 0.7,
            max_bin=64,
            tree_method="hist",
            random_state=42,
        )
        m.fit(z[available], y)
        p = m.predict_proba(z[test + len(x)])
        prior = np.bincount(y) / len(y)
        w = 0.35
        count += 1
        sig, _, default, hard, best = evidence[c]
        order = levels[c].get_indexer(lev)
        lp = np.log(np.maximum(p, 1e-6)) - w * np.log(prior + 0.002)
        scale, margin = (0.25, 0.4) if expanded else (0.35, 0.7)
        comb = lp + scale * sig[:, order] + margin * (order[None, :] == default[:, None])
        chosen = order[comb.argmax(axis=1)]
        use = hard >= 0
        chosen[use] = hard[use]
        v = levels[c].take(chosen)
        out.iloc[test, x.columns.get_loc(c)] = v.to_numpy()
    if expanded:
        # For strong mappings keep deterministic outputs. Allow minority
        # evidence to overturn a common fallback only on unsupported rows.
        for c, (sig, prior, default, hard, best) in evidence.items():
            if best <= 0.85:
                continue
            test = np.flatnonzero(q[c].isna())
            scores = sig + 0.65 * np.log(prior)
            scores[np.arange(len(test)), default] += 1
            chosen = scores.argmax(axis=1)
            use = (hard < 0) & (prior[chosen] < prior[default]) & (prior[chosen] < 0.1)
            out.iloc[test[use], x.columns.get_loc(c)] = levels[c].take(chosen[use]).to_numpy()
    return out, count


def solve(run, x, q, device, start):
    from .compact import refine
    from .neighborhood import small_trees

    initial, trees = small_trees(x, q, start + 16, sparse_fallback="median")
    base = initial["trees"]
    elapsed = time.perf_counter() - start
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(adjust, x, q, base, start + 42)
        out, n, cells = refine(
            run, x, q, base, start + 46, share=True, max_targets=128, max_features=48, max_queries=512
        )
        adjusted, count = future.result()
    nominal = x.select_dtypes(exclude="number").columns
    out[nominal] = adjusted[nominal]
    frames = {"boost": out}
    numeric = x.select_dtypes(include="number")
    for name, frac in [("shrink", 0.8), ("expand", 1.12)]:
        p = out.copy()
        for c in numeric:
            obs = x[c].dropna()
            if len(obs) > 0.2 * len(x):
                continue
            rows = q[c].isna()
            center = obs.median()
            p.loc[rows, c] = (center + frac * (out.loc[rows, c] - center)).clip(obs.min(), obs.max())
        frames[name] = p
    for frame in frames.values():
        if frame.isna().to_numpy().any():
            raise ValueError("Incomplete")
        obs = q.notna().to_numpy()
        np.testing.assert_array_equal(q.to_numpy()[obs], frame.to_numpy()[obs])
    return frames, dict(
        trees=trees, boosted=count, base_seconds=elapsed, tfm_targets=n, tfm_queries=cells
    )
