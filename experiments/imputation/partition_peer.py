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


def main(lift=False):
    import hashlib
    import json
    import signal

    from .common import ROOT, measure, record
    from .joint_lift import score as score_lift
    from .joint_lift import transform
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
            skip = transform(x, q)[0] is x if lift else split(x, y, metric == "rmse") is None
            if skip:
                record(**meta, method="preserve", replay="generalize")
            else:

                def score(run):
                    run.cache = cache
                    if lift:
                        preds, details = score_lift(run, x, q, y, metric)
                        return dict(
                            **details,
                            variants={k: loss_metrics(p, v, y, metric) for k, p in preds.items()},
                        )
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

                measure(dict(**meta, method="lift_down" if lift else "partition_peer"), score, repeats=0)
            signal.alarm(0)


def reconstruct(run, x, cats, base, samples, peer):
    from .companion import pool

    # Reserve at most four extra model calls for uncertain categorical outputs.
    arms = {k: base.copy() for k in ("control", "light", "half")}
    priority = {}
    for j in cats:
        if j not in samples or j not in peer or samples[j].shape[1] > 10:
            continue
        p = pool(samples[j], peer[j], "geometric")
        p = p / p.sum(1, keepdims=True)
        priority[j] = (float((1 - p.max(1)).sum()), p)
    used = 0
    for j in sorted(priority, key=lambda i: -priority[i][0])[:2]:
        c = x.columns[j]
        seen = x[c].notna()
        # Discard the target before constructing either context or query.
        a = x.drop(columns=c)
        levels, codes = np.unique(x.loc[seen, c].to_numpy(float), return_inverse=True)
        y = pd.Series(codes, index=a.loc[seen].index)
        rule = split(a.loc[seen], y, False)
        if rule is None:
            continue
        p = priority[j][1]
        alt, count = predict_halves(run, a.loc[seen], a.loc[~seen], y, "log_loss", p, rule)
        used += count
        for name, w in (("light", 0.25), ("half", 0.5)):
            rows = np.flatnonzero(~seen)
            # Keep any downstream exact-match overrides and all fallback rows.
            change = (base[rows, j] == levels[p.argmax(1)]) & np.any(alt != p, axis=1)
            arms[name][rows[change], j] = levels[((1 - w) * p + w * alt)[change].argmax(1)]
    return arms, used


def compare(root, lift=False):
    from .fixed_report import KEYS
    from .frozen_peer_report import checked
    from .paired import interval, read
    from .tall_peer import PANEL

    names = list(PANEL)
    if len(names) != 5:
        raise ValueError("Unexpected roster")

    track = "lift_down" if lift else "partition_peer"
    d = checked(root, track).set_index(KEYS)
    ref = (
        read(root, "generalize")
        .query(
            "method=='native' and seed==0 and dataset in @names and shift in ['mcar10-mcar10','mcar30-mcar30','mar30-mar30','mcar10-mcar50']"
        )
        .set_index(KEYS)
    )
    if (
        len(d) != 20
        or not d.index.is_unique
        or not d.index.sort_values().equals(ref.index.sort_values())
    ):
        raise ValueError("Unmatched context pilot")
    active = d.method.eq(track)
    if not active.equals(d.variants.notna()) or (
        not active.all() and not d.loc[~active, "replay"].eq("generalize").all()
    ):
        raise ValueError("Unknown context score")
    base = ref.loss.loc[d.index]
    rows = d.loc[active]
    np.testing.assert_allclose(
        rows.variants.map(lambda v: v["base"]["loss"]), base.loc[rows.index], rtol=1e-5, atol=1e-7
    )
    gain = pd.DataFrame(index=d.index)
    print(
        "measured",
        len(rows),
        "different control coverage",
        None if lift else (rows.used != rows.control_rows).sum(),
        "max seconds",
        rows.seconds.max(),
        "peak",
        rows.peak.max(),
    )
    for k in ("direct" if lift else "random", "light", "half"):
        gain[k] = 0.0
        gain.loc[rows.index, k] = 1 - rows.variants.map(lambda v: v[k]["loss"]) / base.loc[rows.index]
        print(k, interval(gain[k]), "harms", (gain[k] < -0.01).sum())
    if not lift:
        print("over random", interval(1 - (1 - gain.half) / (1 - gain.random)))
    print(gain.groupby("dataset").mean() * 100)
    from contextlib import redirect_stdout
    from io import StringIO

    from .pooled_report import evaluate

    with redirect_stdout(StringIO()):
        incumbent = evaluate(root, matches=True)["strict"].loc[rows.index]
    if lift:
        for k in gain:
            print(
                k,
                "vs incumbent",
                interval(1 - rows.variants.map(lambda v: v[k]["loss"]) / incumbent.peer),
            )
    delta = 1 - rows.variants.map(lambda v: v["light"]["loss"]) / incumbent.peer
    print("quarter vs incumbent", delta.groupby("dataset").mean() * 100)


if __name__ == "__main__":
    import sys
    from pathlib import Path

    if "--compare" in sys.argv:
        compare(Path("experiments/runs"), "--lift" in sys.argv)
    else:
        main("--lift" in sys.argv)
