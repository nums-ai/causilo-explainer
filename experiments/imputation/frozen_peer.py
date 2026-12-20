"""Test the fixed-size companion on the remaining TabArena development tasks."""

import hashlib
import json
import subprocess
import sys
import time

from .common import ROOT, measure, record
from .companion import dual
from .rq2 import EXTRA, PILOT, SHIFTS, load, loss_metrics, mask
from .shortcut import route


def eligible(x, q, y, metric):
    if len(x) > 8192 or x.shape[1] > 64 or (metric != "rmse" and y.nunique() > 10):
        return False
    missing = q.isna()
    return bool(missing.to_numpy().any()) and route(x.isna(), missing)[0] != "project"


def case(t):
    start = time.monotonic()
    a, b, y, v, sha = load(t)
    cache = {}
    metric = t["official_metric"]
    for seed in range(3):
        for left, right in SHIFTS + EXTRA:
            if seed and left == right == "original":
                continue
            x = mask(a, a, left, seed)
            q = mask(a, b, right, seed + 1000)
            meta = dict(
                dataset=t["dataset_name"],
                shift=left + "-" + right,
                seed=seed,
                split=sha,
                mask=hashlib.sha256(x.isna().values.tobytes() + q.isna().values.tobytes()).hexdigest(),
            )
            if not eligible(x, q, y, metric):
                record(**meta, method="preserve", replay="router")
                continue
            if time.monotonic() - start > 245:
                record(**meta, method="peer", error="budget")
                continue

            def score(run):
                run.cache = cache
                p, info = dual(run, x, q, y, metric, thin=True)
                return dict(**info, **loss_metrics(p["asymmetric"], v, y, metric))

            measure(dict(**meta, method="peer"), score, repeats=int(seed == 0))


if __name__ == "__main__":
    tasks = [
        t
        for t in json.loads((ROOT / "tabarena_manifest.json").read_text())["tasks"]
        if t["eligible"] and t["dataset_name"] not in PILOT
    ]
    if len(tasks) != 26:
        raise ValueError("Unexpected panel")
    if len(sys.argv) > 1:
        case(tasks[int(sys.argv[1])])
    else:
        stop = time.monotonic() + 2400
        for i, t in enumerate(tasks):
            try:
                if time.monotonic() >= stop:
                    raise TimeoutError("job budget")
                subprocess.run(
                    [sys.executable, "-u", "-m", "experiments.imputation.frozen_peer", str(i)],
                    check=True,
                    timeout=min(290, stop - time.monotonic()),
                )
            except (subprocess.TimeoutExpired, subprocess.CalledProcessError, TimeoutError) as exc:
                record(dataset=t["dataset_name"], method="peer", error=type(exc).__name__)
