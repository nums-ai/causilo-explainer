"""Time the frozen 15471 policy and native on matched seed-zero masks."""

import hashlib
import json
import multiprocessing
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

from .common import ROOT, measure, record
from .frozen_peer import eligible, long_route
from .latent_down import reference
from .rq2 import EXTRA, SHIFTS, load, loss_metrics, mask
from .specialist import predict
from .specialist_pool import packed
from .tall_peer import forecast


def conditions(shard):
    if shard not in range(4):
        raise ValueError("Expected shard 0 to 3")
    pairs = [s for s in SHIFTS + EXTRA if s != ("original", "original")]
    if len(set(pairs)) != len(pairs) or len(pairs) != 8:
        raise ValueError("Unexpected shift roster")
    return pairs[shard::4]


def policy(run, x, q, y, metric, pool):
    if eligible(x, q, y, metric):
        p, info = packed(run, x, q, y, metric, pool, isolated=True)
        return p, "projected_mix", info.get("peer_peak", 0)
    if long_route(x, q, y, metric):
        return forecast(run, x, q, y, metric)[0]["light"], "long", 0
    return reference(run, x, q, y, metric), "reference", 0


def case(task, index, shard):
    a, b, y, v, sha = load(task)
    cache = {}
    metric = task["official_metric"]
    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as pool:
        for i, (left, right) in enumerate(conditions(shard)):
            x = mask(a, a, left, 0)
            q = mask(a, b, right, 1000)
            meta = dict(
                dataset=task["dataset_name"],
                shift=left + "-" + right,
                seed=0,
                split=sha,
                mask=hashlib.sha256(x.isna().values.tobytes() + q.isna().values.tobytes()).hexdigest(),
            )
            arms = ("native", "policy")
            for method in arms if (index + i) % 2 else arms[::-1]:

                def score(run):
                    run.cache = cache
                    if method == "native":
                        p = predict(run, x, q, y, metric, adapt=False)[0]
                        route, peer_peak = "native", 0
                    else:
                        p, route, peer_peak = policy(run, x, q, y, metric, pool)
                    return dict(route=route, peer_peak=peer_peak, **loss_metrics(p, v, y, metric))

                measure(dict(**meta, method=method), score, repeats=20)


def main():
    tasks = [
        t for t in json.loads((ROOT / "tabarena_manifest.json").read_text())["tasks"] if t["eligible"]
    ]
    if len({t["dataset_name"] for t in tasks}) != 34 or len(tasks) != 34:
        raise ValueError("Unexpected table roster")
    shard = int(os.environ["PANEL_SHARD"])
    if os.environ.get("TALL_FULL") != "1":
        raise ValueError("Expected full context")
    if len(sys.argv) == 2:
        index = int(sys.argv[1])
        case(tasks[index], index, shard)
        return
    for i, t in enumerate(tasks):
        try:
            subprocess.run([sys.executable, "-u", "-m", __spec__.name, str(i)], check=True, timeout=900)
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
            record(dataset=t["dataset_name"], shard=shard, error=type(exc).__name__)


if __name__ == "__main__":
    main()
