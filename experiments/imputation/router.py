"""Evaluate a bounded decision without rerunning unchanged verified arms."""

import hashlib
import json
import subprocess
import sys
import time

import numpy as np

from .common import ROOT, measure, record
from .hybrid import decision
from .rq2 import EXTRA, SHIFTS, load, mask
from .shortcut import route, score
from .specialist import signature


def choose(train, query):
    action, cols = route(train, query)
    if action == "native":
        return "native"
    if action == "project":
        prev = signature(train, query)
        if prev is not None and np.array_equal(prev, cols):
            return "adaptive"
        return "project"
    # Don't duplicate wide training examples when a diffuse shift
    # still leaves hundreds of predictors per row.
    if (~query).sum(axis=1).median() >= 256:
        return "native"
    return "adaptive" if decision(train, query) == "blend" else "half"


def run_task(t):
    a, b, y, v, sha = load(t)
    cache = {}
    start = time.perf_counter()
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
                method="router",
                split=sha,
                mask=hashlib.sha256(x.isna().values.tobytes() + q.isna().values.tobytes()).hexdigest(),
            )

            def evaluate(run):
                run.cache = cache
                choice = choose(x.isna(), q.isna())
                if choice in ("native", "adaptive"):
                    return dict(replay=choice)
                if time.perf_counter() - start >= 210:
                    return dict(replay="native", early_stop=True)
                return score(run, x, q, y, v, t["official_metric"])

            measure(meta, evaluate)


if __name__ == "__main__":
    tasks = [
        t for t in json.loads((ROOT / "tabarena_manifest.json").read_text())["tasks"] if t["eligible"]
    ]
    if len(sys.argv) > 1:
        run_task(tasks[int(sys.argv[1])])
    else:
        stop = time.monotonic() + 1800
        for i, t in enumerate(tasks):
            if time.monotonic() >= stop:
                record(dataset=t["dataset_name"], method="router", error="Job budget")
                continue
            try:
                subprocess.run(
                    [sys.executable, "-u", "-m", "experiments.imputation.router", str(i)],
                    timeout=min(290, stop - time.monotonic()),
                    check=True,
                )
            except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as e:
                record(dataset=t["dataset_name"], method="router", error=type(e).__name__)
