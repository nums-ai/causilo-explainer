"""Training-only feature ranking and a two-call specialist on familiar masks."""

import hashlib
import json
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from .common import ROOT, measure, record
from .router import choose
from .rq2 import PILOT, SHIFTS, load, loss_metrics, mask
from .specialist import predict


def group(x, q, y, metric, *, sample=False):
    from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor

    if len(x.columns) < 2:
        return None
    selection = (
        np.random.default_rng(42).choice(len(x), 4096, replace=False)
        if sample and len(x) > 4096
        else slice(None, 4096)
    )
    a = x.iloc[selection]
    z = np.column_stack(
        [
            a[c].to_numpy(float) if pd.api.types.is_numeric_dtype(a[c]) else pd.factorize(a[c])[0]
            for c in a
        ]
    )
    forest = ExtraTreesRegressor if metric == "rmse" else ExtraTreesClassifier
    rank = (
        forest(n_estimators=16, max_depth=6, random_state=42)
        .fit(np.nan_to_num(z, nan=-1), y.iloc[selection])
        .feature_importances_
    )
    for j in np.argsort(-rank)[:3]:
        rows = q.iloc[:, j].isna().to_numpy()
        if rank[j] > 0 and rows.mean() >= 0.08:
            return j, rows
    return None


def trial(run, x, q, y, metric, method, *, sample=False):
    def base(a, b, seed):
        return predict(run, a, b, y, metric, adapt=False, seed=seed)[0]

    p = base(x, q, 42)
    if method == "native":
        return p, 0
    subset = group(x, q, y, metric, sample=sample) if method == "special" else None
    if subset is None:
        return (p + base(x, q, 43)) / 2, 0
    j, rows = subset
    keep = x.columns.delete(j)
    other = base(x[keep], q.loc[rows, keep], 43)
    p[rows] = (p[rows] + other) / 2
    return p, int(rows.sum())


def reorder(run, x, q, y, metric, method):
    # Use four native members and one additional reversed feature order.
    # Compare a full second prediction to an otherwise identical specialist.
    p = predict(run, x, q, y, metric, members=4, adapt=False)[0]
    if method == "native4":
        return p, 0
    subset = group(x, q, y, metric) if method == "drop" else None
    cols = x.columns[::-1]
    rows = np.ones(len(q), bool)
    if subset is not None:
        j, rows = subset
        cols = cols.drop(x.columns[j])
    other = predict(run, x[cols], q.loc[rows, cols], y, metric, adapt=False, seed=43)[0]
    p[rows] = 0.65 * p[rows] + 0.35 * other
    return p, 0 if subset is None else int(rows.sum())


def case(t, alternate=False):
    a, b, y, v, sha = load(t)
    cache = {}
    start = time.monotonic()
    for seed in range(3):
        for left, right in SHIFTS[1:5]:
            x = mask(a, a, left, seed)
            q = mask(a, b, right, 1000 + seed)
            meta = dict(
                dataset=t["dataset_name"],
                shift=left + "-" + right,
                seed=seed,
                split=sha,
                mask=hashlib.sha256(x.isna().values.tobytes() + q.isna().values.tobytes()).hexdigest(),
            )
            if choose(x.isna(), q.isna()) != "native":
                record(**meta, method="preserve", replay="router")
                continue
            methods = ["native4", "reverse", "drop"] if alternate else ["native", "seedpair", "special"]
            for method in np.roll(methods, seed).tolist():

                def score(run):
                    run.cache = cache
                    metric = t["official_metric"]
                    pred, count = (reorder if alternate else trial)(run, x, q, y, metric, method)
                    return dict(specialized=count, **loss_metrics(pred, v, y, metric))

                if time.monotonic() - start > 260:
                    record(**meta, method=method, error="budget")
                    continue
                measure(dict(**meta, method=method), score, repeats=1)


if __name__ == "__main__":
    tasks = [
        t
        for t in json.loads((ROOT / "tabarena_manifest.json").read_text())["tasks"]
        if t["eligible"] and t["dataset_name"] in PILOT
    ]
    alternate = "--order" in sys.argv
    if alternate:
        sys.argv.remove("--order")
    if len(sys.argv) > 1:
        case(tasks[int(sys.argv[1])], alternate)
    else:
        for i, t in enumerate(tasks):
            try:
                subprocess.run(
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "experiments.imputation.familiar",
                        str(i),
                        *(["--order"] if alternate else []),
                    ],
                    check=True,
                    timeout=290,
                )
            except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
                record(dataset=t["dataset_name"], method="familiar", error=type(exc).__name__)
