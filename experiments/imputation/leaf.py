"""Apply shallow, held-out rules only when every split is observable."""

import numpy as np
import pandas as pd


def design(x, q, limit=128):
    if not x.columns.equals(q.columns):
        raise ValueError("Unaligned design")
    cols = []
    for key in x:
        if pd.api.types.is_numeric_dtype(x[key]):
            cols.append(np.r_[x[key].to_numpy(float), q[key].to_numpy(float)])
        else:
            levels = x[key].dropna().unique()
            if len(levels) > 12:
                continue
            idx = pd.Index(levels)
            code = np.r_[idx.get_indexer(x[key]), idx.get_indexer(q[key])]
            cols.extend(np.where(code < 0, np.nan, (code == j).astype(float)) for j in range(len(idx)))
        if len(cols) > limit:
            return None
    return np.column_stack(cols) if cols else None


def honest(x, q, y):
    from sklearn.tree import DecisionTreeClassifier

    if not x.index.equals(y.index):
        raise ValueError("Unaligned labels")
    z = design(x, q)
    levels, codes = np.unique(y, return_inverse=True)
    mass = np.zeros((len(q), len(levels)))
    if z is None or len(x) < 128 or len(levels) > 32:
        return mass
    missing = ~np.isfinite(z)
    matrix = np.where(missing, 0, z).astype(np.float32)
    groups = np.random.default_rng(311).permutation(len(x)) % 3
    for fold in range(3):
        fit = np.flatnonzero(groups != fold)
        test = np.flatnonzero(groups == fold)
        tree = DecisionTreeClassifier(max_depth=6, min_samples_leaf=8, random_state=71)
        tree.fit(matrix[fit], codes[fit])
        ids = np.r_[test, np.arange(len(x), len(z))]
        route = tree.decision_path(matrix[ids]).tocoo()
        col = tree.tree_.feature[route.col]
        used = col >= 0
        skip = np.zeros(len(ids), bool)
        np.logical_or.at(skip, route.row[used], missing[ids[route.row[used]], col[used]])
        node = tree.apply(matrix[ids])
        valid = ~skip[: len(test)]
        counts = np.zeros((tree.tree_.node_count, len(levels)))
        np.add.at(counts, (node[: len(test)][valid], codes[test][valid]), 1)
        support = counts.sum(axis=1)
        prior = np.bincount(codes[fit], minlength=len(levels)) / len(fit)
        chosen = np.argmax(tree.tree_.value[:, 0], axis=1)
        label = tree.classes_[chosen]
        hits = counts[np.arange(len(label)), label]
        ok = (support >= 12) & (hits >= 0.98 * support) & (support * (1 - prior[label]) >= 4)
        leaves = node[len(test) :]
        rows = ok[leaves] & ~skip[len(test) :]
        mass[rows, label[leaves[rows]]] += 1
    return mass


def correct(p, mass, w):
    if p.shape != mass.shape:
        raise ValueError("Unaligned classes")
    n = mass.sum(1, keepdims=True)
    return p + w / 3 * (mass - n * p)


def downstream(run, x, q, y, metric):
    from .record_match import lookup
    from .shortcut import route
    from .specialist_pool import block_peer, estimate

    mass = honest(x, q, y)
    if route(x.isna(), q.isna())[0] == "project":
        p = block_peer(run, x, q, y, metric)[0]["light"]
    else:
        p = estimate(run, x, q, y, metric)[0]["half"]
    donor, conf, count = lookup(x, q, y, metric)
    if count and conf > 0.8:
        p += np.clip((conf - 0.8) * 4, 0, 0.8) * np.nan_to_num(donor - p)
    return {
        k: correct(p, mass, w)
        for k, w in (("original", 0), ("light", 0.2), ("half", 0.5), ("strong", 0.8))
    }, dict(affected=int(mass.any(1).sum()))
