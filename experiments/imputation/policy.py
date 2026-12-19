"""Training-only three-fold candidate selection. No test inputs accepted."""

import numpy as np
from sklearn.model_selection import KFold, StratifiedKFold


def select(run, train, y, metric, shift, seed, candidates, evaluate, mask):
    splitter = KFold if metric == "rmse" else StratifiedKFold
    folds = splitter(n_splits=3, shuffle=True, random_state=seed)
    scores = {m: [] for m in candidates}
    failures = {}
    for i, (a, b) in enumerate(folds.split(train, y)):
        raw = train.iloc[a]
        x, q = raw, train.iloc[b]
        if shift is not None:
            left, right = shift
            x = mask(raw, raw, left, seed + 10000 + i)
            q = mask(raw, q, right, seed + 20000 + i)
        for m in candidates:
            try:
                loss = evaluate(run, x, q, y.iloc[a], y.iloc[b], metric, m, seed)["loss"]
                if not np.isfinite(loss):
                    raise ValueError("Nonfinite validation loss")
                scores[m].append(float(loss))
            except Exception as e:
                failures[m] = type(e).__name__
    valid = {m: np.mean(v) for m, v in scores.items() if len(v) == 3}
    if "native" not in valid:
        raise ValueError("Incomplete native validation")
    best = min(valid, key=valid.get)
    # Prespecified conservative threshold for this development variant.
    if valid[best] >= 0.98 * valid["native"]:
        best = "native"
    return best, dict(oof=scores, failed_candidates=failures, selected=best)
