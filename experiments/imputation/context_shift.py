"""Separate observed-value shift adaptation from mask-only block validation."""

import hashlib
import json
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from .batch_policy import resample
from .common import ROOT, measure, record
from .rq2 import EXTRA, PILOT, SHIFTS, load, loss_metrics, mask
from .specialist import predict


def propensities(a, b):
    """Estimate additional dropout among observed training cells using training bins."""
    x = a.dropna()
    z = b.dropna()
    if len(x) < 60 or len(z) < 40:
        return None
    if pd.api.types.is_numeric_dtype(x):
        cuts = np.unique(np.quantile(x, np.arange(1, 8) / 8))
        i, j = (np.searchsorted(cuts, v) for v in (x, z))
    else:
        i, levels = pd.factorize(x)
        j = levels.get_indexer(z)
    n = np.bincount(i)
    m = np.bincount(j[j >= 0], minlength=len(n))[: len(n)]
    global_rate = np.clip(1 - (len(z) / len(b)) / (len(x) / len(a)), 0, 1)
    if global_rate < 0.05 or global_rate > 0.95:
        return None
    # Conditional on the observed sample sizes, require a distribution shift.
    expected = n * len(z) / len(x)
    valid = expected >= 5
    df = int(valid.sum()) - 1
    chi = ((m[valid] - expected[valid]) ** 2 / expected[valid]).sum() / (1 + len(z) / len(x))
    if df < 1 or chi < df + 3 * np.sqrt(2 * df):
        return None
    raw = np.clip(1 - m * len(a) / (np.maximum(n, 1) * len(b)), 0, 1)
    shrink = expected / (expected + 20)
    rate = global_rate + shrink * (raw - global_rate)
    return rate[i]


def training_view(x, q, weighted):
    """Keep exactly the random arm's per-column additional mask counts."""
    extra = resample(x, q.isna().to_numpy(), 42, True)
    hidden = (extra.isna() & x.notna()).to_numpy()
    rng = np.random.default_rng(43)
    signals = 0
    if weighted:
        for j, c in enumerate(x):
            count = hidden[:, j].sum()
            if not count:
                continue
            p = propensities(x[c], q[c])
            if p is None:
                continue
            # A common odds offset calibrates the fixed-size sample.
            odds = np.log(np.clip(p, 1e-6, 1)) - np.log(np.clip(1 - p, 1e-6, 1))
            priority = odds + rng.logistic(size=len(p))
            loc = np.flatnonzero(x[c].notna().to_numpy())
            hidden[:, j] = False
            hidden[loc[np.argsort(priority)[-count:]], j] = True
            signals += 1
    return x.mask(hidden), signals, int(hidden.sum())


def base(run, x, q, y, metric):
    return predict(run, x, q, y, metric, adapt=False)[0]


def diffuse(run, x, q, y, metric, weighted):
    view, n, count = training_view(x, q, weighted)
    a = pd.concat([x, view], ignore_index=True)
    u = pd.concat([y, y], ignore_index=True)
    p = base(run, x, q, y, metric)
    other = base(run, a, q, u, metric)
    return (p + other) / 2, dict(signal_columns=n, additional=count, context=len(a))


def block(missing):
    rows = missing.to_numpy()
    vals, counts = np.unique(rows, axis=0, return_counts=True)
    for j in np.argsort(-counts):
        cols = vals[j]
        if 0.2 <= cols.mean() <= 0.8 and counts[j] >= 0.25 * len(rows):
            return cols
    return None


def block_model(run, x, q, y, metric, cols):
    from sklearn.model_selection import train_test_split

    reg = metric == "rmse"
    fit, val = train_test_split(
        np.arange(len(x)), test_size=0.2, random_state=42, stratify=None if reg else y
    )
    fit = fit[:1024]
    val = val[:512]
    train = x.iloc[fit]
    u = y.iloc[fit]
    held = x.iloc[val].copy()
    held.iloc[:, cols] = np.nan
    a = base(run, train, held, u, metric)
    b = base(run, train.iloc[:, ~cols], held.iloc[:, ~cols], u, metric)
    weights = [0, 0.25, 0.5, 0.75, 1.0]
    losses = [
        loss_metrics(a * (1 - w) + b * w, y.iloc[val], u, "rmse" if reg else "log_loss")["loss"]
        for w in weights
    ]
    w = weights[int(np.argmin(losses))]
    use = q.iloc[:, cols].isna().all(axis=1).to_numpy()
    p = base(run, x, q, y, metric)
    if w > 0:
        sp = base(run, x.iloc[:, ~cols], q.loc[use].iloc[:, ~cols], y, metric)
        p[use] = (1 - w) * p[use] + w * sp
    return p, dict(weight=w, validation=losses, projected=int(use.sum()))


def case(t):
    a, b, y, v, sha = load(t)
    cache = {}
    start = time.monotonic()
    for seed in range(3):
        for left, right in SHIFTS + EXTRA:
            if seed and left == right == "original":
                continue
            x = mask(a, a, left, seed)
            q = mask(a, b, right, 1000 + seed)
            meta = dict(
                dataset=t["dataset_name"],
                shift=left + "-" + right,
                seed=seed,
                split=sha,
                mask=hashlib.sha256(x.isna().values.tobytes() + q.isna().values.tobytes()).hexdigest(),
            )
            cols = block(q.isna())
            if cols is not None:
                methods = ["block_cv"]
            elif x.isna().to_numpy().mean() < 0.05 and q.isna().to_numpy().mean() >= 0.15:
                methods = ["random", "weighted"][:: 1 if seed != 1 else -1]
            else:
                record(**meta, method="preserve", replay="router")
                continue
            for method in methods:
                if time.monotonic() - start >= 250:
                    record(**meta, method=method, error="budget")
                    continue

                def score(run):
                    run.cache = cache
                    metric = t["official_metric"]
                    if method == "block_cv":
                        p, stats = block_model(run, x, q, y, metric, cols)
                    else:
                        p, stats = diffuse(run, x, q, y, metric, method == "weighted")
                    return dict(**stats, **loss_metrics(p, v, y, metric))

                measure(dict(**meta, method=method), score, repeats=int(seed == 0))


if __name__ == "__main__":
    tasks = [
        t
        for t in json.loads((ROOT / "tabarena_manifest.json").read_text())["tasks"]
        if t["eligible"] and t["dataset_name"] in PILOT
    ]
    if len(sys.argv) > 1:
        case(tasks[int(sys.argv[1])])
    else:
        for i, t in enumerate(tasks):
            try:
                subprocess.run(
                    [sys.executable, "-u", "-m", "experiments.imputation.context_shift", str(i)],
                    check=True,
                    timeout=290,
                )
            except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
                record(dataset=t["dataset_name"], method="context_shift", error=type(exc).__name__)
