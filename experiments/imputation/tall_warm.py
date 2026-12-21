"""Matched cold and repeated timing for the observed long native routes."""

import hashlib
import json
import multiprocessing
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext

from .common import ROOT, measure, record
from .frozen_peer import long_route
from .rq2 import load, loss_metrics, mask
from .specialist import predict
from .tall_peer import PANEL, forecast

TASKS = sorted(
    PANEL
    + [
        "Food_Delivery_Time",
        "HR_Analytics_Job_Change_of_Data_Scientists",
        "miami_housing",
        "online_shoppers_intention",
    ]
)


def case(t):
    a, b, y, v, sha = load(t)
    x, q = mask(a, a, "mcar30", 1), mask(a, b, "mcar30", 1001)
    metric = t["official_metric"]
    cache = {}
    order = ["native", "light"]
    if TASKS.index(t["dataset_name"]) % 2:
        order.reverse()
    isolated = bool(os.getenv("ASYNC_LONG"))
    executor = (
        ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn"))
        if isolated
        else nullcontext()
    )
    with executor as pool:
        run_pair(t, x, q, y, v, metric, order, cache, sha, pool)


def run_pair(t, x, q, y, v, metric, order, cache, sha, pool):
    for method in order:

        def score(run):
            run.cache = cache
            if method == "native":
                p = predict(run, x, q, y, metric, adapt=False)[0]
            else:
                if not long_route(x, q, y, metric):
                    raise ValueError("Changed route")
                if pool is None:
                    p = forecast(run, x, q, y, metric)[0]["light"]
                else:
                    from .specialist_pool import peer_job
                    from .wide_peer import fuse

                    future = pool.submit(peer_job, x, q, y, metric, False)
                    base = predict(run, x, q, y, metric, adapt=False)[0]
                    peer, fit, calls, peak = future.result()
                    run.fit += fit
                    run.calls += calls
                    p = base + 0.25 * (peer - base) if metric == "rmse" else fuse(base, peer, 0.25)
                    return dict(**loss_metrics(p, v, y, metric), peer_peak=peak)
            return loss_metrics(p, v, y, metric)

        measure(
            dict(
                dataset=t["dataset_name"],
                seed=1,
                shift="mcar30-mcar30",
                split=sha,
                mask=hashlib.sha256(x.isna().values.tobytes() + q.isna().values.tobytes()).hexdigest(),
                method=method,
            ),
            score,
            repeats=20,
        )


if __name__ == "__main__":
    roster = {
        t["dataset_name"]: t
        for t in json.loads((ROOT / "tabarena_manifest.json").read_text())["tasks"]
        if t["eligible"]
    }
    if len(sys.argv) > 1:
        case(roster[sys.argv[1]])
    else:
        for task in TASKS:
            try:
                subprocess.run(
                    [sys.executable, "-u", "-m", __spec__.name, task], timeout=290, check=True
                )
            except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
                record(dataset=task, method="light", error=type(exc).__name__)
