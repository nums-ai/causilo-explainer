"""A bounded full-row classifier with correlated numerical differences."""

import time

import numpy as np
import pandas as pd


def design(x, q):
    if not x.columns.equals(q.columns) or x.shape[1] > 64 or len(x) > 100000 or len(q) > 50000:
        raise ValueError("Outside large classification screen")
    features = []
    continuous = []
    for j, c in enumerate(x):
        a, b = x[c], q[c]
        if pd.api.types.is_numeric_dtype(a):
            data = np.r_[a.to_numpy(float), b.to_numpy(float)]
            if a.nunique() >= 64:
                continuous.append(j)
        else:
            levels = a.value_counts().index
            code = np.r_[levels.get_indexer(a), levels.get_indexer(b)]
            data = np.where(code >= 0, code, np.nan)
        features.append(data)
    data = np.column_stack(features)
    # Select pairs on observed training ranks and similar scales.
    extra = []
    if len(continuous) > 1:
        ids = np.random.default_rng(417).permutation(len(x))[:8192]
        a = pd.DataFrame(data[ids][:, continuous])
        corr = a.corr(method="spearman", min_periods=256).to_numpy()
        width = (a.quantile(0.75) - a.quantile(0.25)).to_numpy()
        pairs = []
        for i, j in zip(*np.triu_indices(len(width), 1)):
            if corr[i, j] > 0.60 and 0 < max(width[i], width[j]) <= 4 * min(width[i], width[j]):
                pairs.append((corr[i, j], continuous[i], continuous[j]))
        for _, i, j in sorted(pairs, reverse=True)[:12]:
            extra.append(data[:, i] - data[:, j])
    return data.astype(np.float32), np.column_stack(extra).astype(np.float32) if extra else None


def train(data, y):
    from xgboost import XGBClassifier

    labels = np.unique(y, return_inverse=True)[1]
    model = XGBClassifier(
        n_estimators=192,
        max_depth=7,
        learning_rate=0.085,
        colsample_bytree=0.9,
        subsample=0.9,
        min_child_weight=4,
        reg_lambda=2,
        max_bin=256,
        tree_method="hist",
        n_jobs=4,
        random_state=81,
    )
    model.fit(data[: len(y)], labels)
    p = model.predict_proba(data[len(y) :]).astype(float)
    return p / p.sum(1, keepdims=True)


def peers(x, q, y):
    if not x.index.equals(y.index) or not 2 <= y.nunique() <= 10:
        raise ValueError("Invalid training labels")
    start = time.monotonic()
    data, extra = design(x, q)
    built = time.monotonic()
    basic = train(data, y)
    fitted = time.monotonic()
    enriched = train(np.column_stack((data, extra)), y) if extra is not None else basic
    return (
        basic,
        enriched,
        dict(
            columns=0 if extra is None else extra.shape[1],
            build_seconds=built - start,
            plain_seconds=fitted - built,
            enriched_seconds=time.monotonic() - fitted,
        ),
    )


def enrich(x, q):
    """Use only context rows for the decision. A missing operand stays missing."""
    _, extra = design(x, q)
    if extra is None or extra.shape[1] < 3:
        return x, q
    a, b = x.copy(), q.copy()
    for i, values in enumerate(extra.T):
        key = f"__paired_{i}"
        if key in x:
            raise ValueError("Reserved difference column")
        a[key] = values[: len(x)]
        b[key] = values[len(x) :]
    return a, b


def pilot():
    import json

    from sklearn.metrics import log_loss

    from .rq2 import ROOT, load, mask

    for t in json.loads((ROOT / "tabarena_manifest.json").read_text())["tasks"]:
        if t["task_id"] not in (363628, 363630, 363699):
            continue
        a, _, y, _, _ = load(t)
        z = mask(a, a, "mcar30", 0)
        idx = np.random.default_rng(471).permutation(len(a))
        train_rows, val = idx[8192:], idx[:8192]
        p, r, info = peers(z.iloc[train_rows], z.iloc[val], y.iloc[train_rows])
        print(t["dataset_name"], info, log_loss(y.iloc[val], p), log_loss(y.iloc[val], r))


if __name__ == "__main__":
    pilot()


def applicable(x):
    for c in x:
        seen = x[c].notna()
        if seen.all() or x[c].nunique() < 2:
            continue
        a = x.drop(columns=c)
        train = a[seen]
        if enrich(train, a[~seen])[0] is not train:
            return True
    return False
