"""Rescale predictor axes using conditional profiles of other training inputs."""

import numpy as np
import pandas as pd


def partition(s):
    ok = s.notna().to_numpy()
    v = s.to_numpy()[ok]
    levels, ids = np.unique(v, return_inverse=True)
    ordered = pd.api.types.is_numeric_dtype(s)
    if ordered and len(levels) > 16:
        cuts = np.unique(np.quantile(v, np.arange(1, 16) / 16))
        _, ids = np.unique(np.searchsorted(cuts, v), return_inverse=True)
        levels = np.bincount(ids, weights=v) / np.bincount(ids)
    if len(levels) < 2 or len(levels) > 32:
        return None
    block = np.zeros((len(s), len(levels)))
    block[ok] = np.eye(len(levels))[ids]
    return levels, block, ordered


def transform(train, query):
    if not train.columns.equals(query.columns):
        raise ValueError("Feature schema mismatch")
    if not 2 <= train.shape[1] <= 32 or not 64 <= len(train) <= 16384:
        return train, query
    parts = {c: p for c in train if (p := partition(train[c])) is not None}
    if len(parts) < 2:
        return train, query
    widths = [p[1].shape[1] for p in parts.values()]
    edges = np.cumsum([0, *widths])
    design = np.concatenate([p[1] for p in parts.values()], axis=1)
    joint = design.T @ design
    counts = np.diag(joint)
    a, b = train.copy(), query.copy()
    for i, (c, (levels, block, ordered)) in enumerate(parts.items()):
        if len(levels) < 3:
            continue
        first, last = edges[i : i + 2]
        # Exclude the input's own histogram from the profile.
        rows = joint[first:last].copy()
        rows[:, first:last] = 0
        sizes = counts[first:last]
        profile = rows / (sizes[:, None] + 16)
        pooled = rows.sum(0) / sizes.sum()
        profile -= pooled[None, :] * (sizes / (sizes + 16))[:, None]
        if ordered:
            gap = np.linalg.norm(np.diff(profile, axis=0), axis=1)
            if gap.sum() < 1e-8:
                continue
            rank = (np.cumsum(sizes) - 0.5 * sizes) / sizes.sum()
            coordinate = 0.5 * rank + 0.5 * np.r_[0, np.cumsum(gap)] / gap.sum()
            for frame in (a, b):
                frame[c] = np.interp(frame[c].to_numpy(float), levels, coordinate)
        else:
            _, s, v = np.linalg.svd(profile * np.sqrt(sizes[:, None]), full_matrices=False)
            if s[0] < 1e-8:
                continue
            axis = v[0]
            value = profile @ axis * np.sign(axis[np.argmax(abs(axis))])
            mapping = pd.Series(np.argsort(np.argsort(value)), index=levels)
            for frame in (a, b):
                frame[c] = frame[c].astype(object).map(mapping).astype(float)
    return a, b
