"""Estimate a conditional predictor on either side of one stable training split."""

import numpy as np
import pandas as pd


def split(x, y, reg):
    """Choose a balanced split with concordant response differences across halves."""
    if not y.index.equals(x.index):
        raise ValueError("Misaligned training rows")
    if len(x) < 320 or len(x) > 100000 or x.shape[1] > 64:
        return None
    if reg:
        label = y.to_numpy(float)[:, None]
    else:
        if not 2 <= y.nunique() <= 10:
            return None
        label = np.eye(y.nunique())[np.unique(y, return_inverse=True)[1]]
    var = label.var(0).sum()
    if var <= 0:
        return None
    folds = np.random.default_rng(557).permutation(len(x)) % 2
    best = None
    for c in x:
        col = x[c]
        ok = col.notna().to_numpy()
        if ok.mean() < 0.35:
            continue
        if pd.api.types.is_numeric_dtype(col):
            value = col.median()
            side = (col <= value).to_numpy()
            levels = None
        else:
            count = col.value_counts()
            levels = count.index[count.cumsum() - count / 2 <= ok.sum() / 2]
            side = col.isin(levels).to_numpy()
            value = None
        cells = (folds + 2 * side)[ok]
        n = np.bincount(cells, minlength=4)
        if n.min() < max(24, 0.08 * ok.sum()):
            continue
        total = np.zeros((4, label.shape[1]))
        np.add.at(total, cells, label[ok])
        means = total / n[:, None]
        a, b = means[:2] - means[2:]
        score = (a @ b) * n[:2].sum() * n[2:].sum() / (len(x) * ok.sum() * var)
        if score > 0.01 and (best is None or score > best[0]):
            best = (float(score), c, value, levels, side, ok)
    return best


def predict_halves(run, x, q, y, metric, base, rule, *, random=False):
    from .specialist import predict

    _, c, value, levels, side, ok = rule
    test = (q[c] <= value if levels is None else q[c].isin(levels)).to_numpy()
    out = base.copy()
    used = 0
    if random:
        side = side.copy()
        side[ok] = np.random.default_rng(914).permutation(side[ok])
    for flag in (True, False):
        context = ok & (side == flag)
        rows = q[c].notna().to_numpy() & (test == flag)
        if not rows.any() or (metric != "rmse" and y[context].nunique() != y.nunique()):
            continue
        out[rows] = predict(run, x.loc[context], q.loc[rows], y[context], metric, adapt=False)[0]
        used += int(rows.sum())
    return out, used


def main():
    import hashlib
    import json
    import signal

    from .common import ROOT, measure, record
    from .rq2 import SHIFTS, load, loss_metrics, mask
    from .specialist import predict
    from .tall_peer import PANEL

    cache = {}
    for task in json.loads((ROOT / "tabarena_manifest.json").read_text())["tasks"]:
        if task["dataset_name"] not in PANEL:
            continue
        a, b, y, v, sha = load(task)
        metric = task["official_metric"]
        for left, right in SHIFTS[1:5]:
            signal.alarm(290)
            x, q = mask(a, a, left, 0), mask(a, b, right, 1000)
            meta = dict(
                dataset=task["dataset_name"],
                seed=0,
                shift=left + "-" + right,
                split=sha,
                mask=hashlib.sha256(x.isna().values.tobytes() + q.isna().values.tobytes()).hexdigest(),
            )
            if split(x, y, metric == "rmse") is None:
                record(**meta, method="preserve", replay="generalize")
            else:

                def score(run):
                    run.cache = cache
                    rule = split(x, y, metric == "rmse")
                    base = predict(run, x, q, y, metric, adapt=False)[0]
                    local, used = predict_halves(run, x, q, y, metric, base, rule)
                    control, control_rows = predict_halves(run, x, q, y, metric, base, rule, random=True)
                    preds = dict(
                        base=base,
                        half=(base + local) / 2,
                        light=0.75 * base + 0.25 * local,
                        random=(base + control) / 2,
                    )
                    return dict(
                        used=used,
                        control_rows=control_rows,
                        strength=rule[0],
                        variants={k: loss_metrics(p, v, y, metric) for k, p in preds.items()},
                    )

                measure(dict(**meta, method="partition_peer"), score, repeats=0)
            signal.alarm(0)


if __name__ == "__main__":
    main()
