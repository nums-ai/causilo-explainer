"""Extend native decisions only. Scenario names are confined to the evaluation harness."""

import hashlib
import json
import subprocess
import sys
import time

from .common import ROOT, measure, record
from .familiar import group, trial
from .router import choose
from .rq2 import EXTRA, PILOT, SHIFTS, load, loss_metrics, mask


def eligible(x, q):
    return (
        choose(x.isna(), q.isna()) == "native"
        and x.isna().to_numpy().mean() >= 0.05
        and q.isna().to_numpy().any()
    )


def case(t, *, seeds=range(3), rescue=False):
    a, b, y, v, sha = load(t)
    cache = {}
    start = time.monotonic()
    for seed in seeds:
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
            if not eligible(x, q):
                record(**meta, method="preserve", replay="router")
                continue
            if rescue and group(x, q, y, t["official_metric"]) is not None:
                record(**meta, method="preserve", replay="special")
                continue
            if time.monotonic() - start > 250:
                record(**meta, method="special", error="budget")
                continue

            def score(run):
                run.cache = cache
                metric = t["official_metric"]
                pred, count = trial(run, x, q, y, metric, "special", sample=rescue)
                return dict(
                    prefix_levels=y.iloc[:4096].nunique(),
                    levels=y.nunique(),
                    specialized=count,
                    **loss_metrics(pred, v, y, metric),
                )

            measure(dict(**meta, method="special"), score, repeats=int(seed == 0 and not rescue))


if __name__ == "__main__":
    tasks = [
        t
        for t in json.loads((ROOT / "tabarena_manifest.json").read_text())["tasks"]
        if t["eligible"] and t["dataset_name"] not in PILOT
    ]
    if len(sys.argv) > 1:
        case(tasks[int(sys.argv[1])])
    else:
        stop = time.monotonic() + 2400
        for i, t in enumerate(tasks):
            try:
                if time.monotonic() >= stop:
                    raise TimeoutError("job budget")
                subprocess.run(
                    [sys.executable, "-u", "-m", "experiments.imputation.frozen_group", str(i)],
                    check=True,
                    timeout=min(290, stop - time.monotonic()),
                )
            except (subprocess.TimeoutExpired, subprocess.CalledProcessError, TimeoutError) as exc:
                record(dataset=t["dataset_name"], method="special", error=type(exc).__name__)
