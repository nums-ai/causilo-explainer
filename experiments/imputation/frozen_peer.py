"""Test the fixed-size companion on the remaining TabArena development tasks."""

import hashlib
import json
import os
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


def long_route(x, q, y, metric):
    if not (8192 < len(x) <= 40000 and len(q) <= 20480 and x.shape[1] <= 64):
        return False
    if metric != "rmse" and y.nunique() > 10:
        return False
    missing = q.isna()
    return bool(missing.to_numpy().any()) and route(x.isna(), missing)[0] == "native"


def case(t):
    start = time.monotonic()
    a, b, y, v, sha = load(t)
    cache = {}
    matches = os.getenv("FROZEN_MATCHES") == "1"
    block = os.getenv("FROZEN_BLOCK") == "1"
    dropout = os.getenv("FROZEN_DROPOUT") == "1"
    tall = os.getenv("FROZEN_TALL") == "1"
    reuse = set((ROOT / "tall_replay.txt").read_text().splitlines()) if tall else set()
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
            if matches:
                from .record_match import lookup

                confidence = count = 0
                if (left != right or left != "original") and (metric == "rmse" or y.nunique() <= 10):
                    _, confidence, count = lookup(x, q, y, metric)
                if confidence <= 0.8 or count == 0:
                    record(**meta, method="preserve", replay="projected_peer", confidence=confidence)
                    continue
            if dropout or block:
                from .dropout import propensities

                if (
                    left == right == "original"
                    or len(x) > 40000
                    or len(q) > 20480
                    or x.shape[1] > 64
                    or (metric != "rmse" and y.nunique() > 10)
                    or route(x.isna(), q.isna())[0] != ("project" if block else "half")
                ):
                    record(**meta, method="preserve", replay="long_policy")
                    continue
                if dropout and not propensities(x, q)[2]:
                    record(**meta, method="preserve", replay="long_policy", slope=0.0)
                    continue
            if tall:
                if left == right == "original" or not long_route(x, q, y, metric):
                    record(**meta, method="preserve", replay="projected_mix")
                    continue
                if meta["mask"] in reuse:
                    record(**meta, method="preserve", replay="tall_full")
                    continue
            special = os.getenv("FROZEN_SPECIAL") == "1"
            consensus = os.getenv("FROZEN_CONSENSUS") == "1"
            if consensus and (
                not eligible(x, q, y, metric) or metric == "rmse" or left == right == "original"
            ):
                record(**meta, method="preserve", replay="frozen_peer")
                continue
            if not matches and not block and not dropout and not tall and not eligible(x, q, y, metric):
                record(**meta, method="preserve", replay="router")
                continue
            if time.monotonic() - start > 245:
                record(**meta, method="peer", error="budget")
                continue

            def score(run):
                run.cache = cache
                if matches:
                    from .record_match import forecast as correct

                    outputs, info = correct(run, x, q, y, metric, extension=True)
                    return dict(
                        **info,
                        variants={
                            k: loss_metrics(outputs[k], v, y, metric) for k in ("original", "strict")
                        },
                    )
                if block:
                    from .specialist_pool import block_peer

                    outputs, info = block_peer(run, x, q, y, metric, expanded=True)
                    return dict(
                        **info, variants={k: loss_metrics(p, v, y, metric) for k, p in outputs.items()}
                    )
                if dropout:
                    from .dropout import forecast as adapted

                    outputs, info = adapted(run, x, q, y, metric)
                    return dict(
                        **info, variants={k: loss_metrics(p, v, y, metric) for k, p in outputs.items()}
                    )
                if tall:
                    from .tall_peer import forecast as full

                    outputs, info = full(run, x, q, y, metric)
                    return dict(
                        **info,
                        variants={k: loss_metrics(outputs[k], v, y, metric) for k in ("base", "light")},
                    )
                if special:
                    from .specialist_pool import estimate

                    outputs, info = estimate(run, x, q, y, metric)
                    return dict(
                        **info,
                        variants={k: loss_metrics(p, v, y, metric) for k, p in outputs.items()},
                    )
                if consensus:
                    from .consensus import forecast

                    outputs, info = forecast(run, x, q, y, metric)
                    return dict(
                        **info,
                        variants={
                            k: loss_metrics(outputs[k], v, y, metric)
                            for k in ("original", "logpool", "batch_logpool")
                        },
                    )
                p, info = dual(run, x, q, y, metric, thin=True)
                return dict(**info, **loss_metrics(p["asymmetric"], v, y, metric))

            measure(
                dict(
                    **meta,
                    method="matches"
                    if matches
                    else "block"
                    if block
                    else "dropout"
                    if dropout
                    else "long"
                    if tall
                    else "special"
                    if special
                    else "consensus"
                    if consensus
                    else "peer",
                ),
                score,
                repeats=int(seed == (1 if tall else 0)),
            )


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
