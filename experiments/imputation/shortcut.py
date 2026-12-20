"""Skip completion on familiar masks, project shared losses, otherwise bound augmentation."""

import hashlib
import json
import subprocess
import sys
import time

import numpy as np

from .common import ROOT, measure, record
from .rq2 import load, loss_metrics, mask
from .specialist import predict
from .supplement import augment


def route(train, query):
    if not train.columns.equals(query.columns) or any(
        t != np.dtype(bool) for t in (*train.dtypes, *query.dtypes)
    ):
        raise ValueError("Expected boolean masks on the same schema")
    excess = query.mean().to_numpy() - train.mean().to_numpy()
    if np.maximum(excess, 0).mean() < 0.1:
        return "native", None
    lost = excess >= 0.25
    if 1 <= lost.sum() < len(excess):
        rows = query.to_numpy()[:, lost].all(1)
        if rows.mean() >= 0.15 and rows.mean() - train.to_numpy()[:, lost].all(1).mean() >= 0.10:
            return "project", lost
    if train.to_numpy().mean() < 0.05 and np.maximum(excess, 0).mean() >= 0.15:
        return "half", None
    return "native", None


def score(run, x, q, y, v, metric):
    start = time.perf_counter()
    choice, pattern = route(x.isna(), q.isna())
    if choice == "project":
        active = q.iloc[:, pattern].isna().all(axis=1).to_numpy()
        pred = None
        for use in [False, True]:
            subset = active == use
            if not subset.any():
                continue
            cols = x.columns[~pattern] if use else x.columns
            p, _ = predict(run, x.loc[:, cols], q.loc[subset, cols], y, metric, adapt=False)
            if pred is None:
                pred = np.empty((len(q), *p.shape[1:]))
            pred[subset] = p
    else:
        pred, _ = predict(run, x, q, y, metric, adapt=False)
        if choice == "half" and time.perf_counter() - start < 20:
            a, u = augment(x, y, q.isna(), half=True)
            second, _ = predict(run, a, q, u, metric, adapt=False)
            pred = (pred + second) / 2
        elif choice == "half":
            choice = "native_timeout"
    return dict(selected=choice, **loss_metrics(pred, v, y, metric))


def case(t):
    a, b, y, v, sha = load(t)
    cache = {}
    for left, right in [
        ("mcar10", "mcar10"),
        ("original", "block30"),
        ("mar30", "block30"),
        ("original", "mcar30"),
    ]:
        x = mask(a, a, left, 0)
        q = mask(a, b, right, 1000)

        def evaluate(run):
            run.cache = cache
            return score(run, x, q, y, v, t["official_metric"])

        measure(
            dict(
                dataset=t["dataset_name"],
                shift=left + "-" + right,
                seed=0,
                method="shortcut",
                split=sha,
                mask=hashlib.sha256(x.isna().values.tobytes() + q.isna().values.tobytes()).hexdigest(),
            ),
            evaluate,
        )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        case(
            next(
                t
                for t in json.loads((ROOT / "tabarena_manifest.json").read_text())["tasks"]
                if t["task_id"] == int(sys.argv[1])
            )
        )
    else:
        for task in (363677, 363683):
            try:
                subprocess.run(
                    [sys.executable, "-u", "-m", "experiments.imputation.shortcut", str(task)],
                    timeout=290,
                    check=True,
                )
            except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as e:
                record(dataset=str(task), method="shortcut", error=type(e).__name__)
