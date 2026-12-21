"""Time the frozen cover policy with CPU preparation overlapped with the native fit."""

import hashlib
import json
import multiprocessing
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np

from .common import ROOT, measure, record
from .cover_down import importance, plan
from .latent_down import reference
from .rq2 import EXTRA, PILOT, SHIFTS, load, loss_metrics, mask
from .shortcut import route
from .specialist import predict
from .supplement import augment


def prepare(x, missing, y, metric, diffuse):
    start = time.perf_counter()
    groups = plan(x.isna(), missing, importance(x, y, metric), limit=1 if diffuse else 2)
    rank = time.perf_counter() - start
    if diffuse:
        remaining = np.ones(len(missing), bool)
        if groups:
            remaining &= ~groups[0][1]
        groups.append(([], remaining))
    jobs = []
    for cols, rows in groups:
        if not rows.any():
            continue
        keep = x.columns.delete(cols) if cols else x.columns
        train, labels = x[keep], y
        if diffuse:
            train, labels = augment(train, y, missing.loc[rows, keep], half=True)
        jobs.append((keep, rows, train, labels))
    return jobs, rank, time.perf_counter() - start


def batched(run, jobs, q, metric):
    import pandas as pd

    from .adapter import Downstream
    from .rq2 import aligned_probabilities

    if not jobs:
        return []
    reg = metric == "rmse"
    model = Downstream(run.backend("regression" if reg else "classification"), run.cache).model
    contexts = {str(i): (x, y) for i, (_, _, x, y) in enumerate(jobs)}
    queries = {str(i): q.loc[rows, keep] for i, (keep, rows, _, _) in enumerate(jobs)}
    start = time.perf_counter()
    model.fit_batched(contexts)
    run.fit += time.perf_counter() - start
    p = model.predict_batched(queries) if reg else model.predict_proba_batched(queries)
    values = []
    for k, (_, y) in contexts.items():
        if reg:
            values.append(p[k])
        else:
            a = aligned_probabilities(pd.DataFrame(p[k], columns=model.classes_batched_[k]), y)
            values.append(a / a.sum(1, keepdims=True))
    return values


def infer(run, x, q, y, metric, pool, pack=False):
    missing = q.isna()
    action, _ = route(x.isna(), missing)
    if action == "project" or x.shape[1] > 128 or not missing.to_numpy().any():
        return reference(run, x, q, y, metric), dict(paths=0)
    diffuse = action == "half"
    request = pool.submit(prepare, x, missing, y, metric, diffuse)
    start = time.perf_counter()
    base = predict(run, x, q, y, metric, adapt=False)[0]
    first = time.perf_counter()
    jobs, rank, prep = request.result()
    ready = time.perf_counter()
    out = base.copy()
    blocks = batched(run, jobs, q, metric) if pack else None
    for i, (keep, rows, train, labels) in enumerate(jobs):
        block = (
            blocks[i] if pack else predict(run, train, q.loc[rows, keep], labels, metric, adapt=False)[0]
        )
        weight = 0.8 if diffuse else 0.5
        out[rows] = (1 - weight) * base[rows] + weight * block
    return out, dict(
        paths=len(jobs),
        rank_time=rank,
        prep_time=prep,
        first_time=first - start,
        wait_time=ready - first,
        remaining_time=time.perf_counter() - ready,
    )


def case(t, pack=False, sparse=False, joint=False):
    matches = joint and bool(os.getenv("IMPUTE_MATCHTIME"))
    block = joint and bool(os.getenv("IMPUTE_BLOCKTIME"))
    isolated = joint and bool(os.getenv("IMPUTE_ISOLATED"))
    streams = joint and bool(os.getenv("IMPUTE_STREAMS"))
    arm = (
        "matchtime"
        if matches
        else "blocktime"
        if block
        else "isolated"
        if isolated
        else (
            "streams"
            if streams
            else "jointpool"
            if joint
            else "sparse_warm"
            if sparse
            else "packed"
            if pack
            else "overlap"
        )
    )
    a, b, y, v, sha = load(t)
    cache = {}
    start = time.monotonic()
    metric = t["official_metric"]
    executor = (
        ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn"))
        if isolated
        else ThreadPoolExecutor(max_workers=1)
    )
    with executor as pool:
        for i, (left, right) in enumerate(SHIFTS + EXTRA):
            if left == right == "original":
                continue
            x = mask(a, a, left, 0)
            q = mask(a, b, right, 1000)
            if block and route(x.isna(), q.isna())[0] != "project":
                continue
            meta = dict(
                dataset=t["dataset_name"],
                shift=left + "-" + right,
                seed=0,
                split=sha,
                mask=hashlib.sha256(x.isna().values.tobytes() + q.isna().values.tobytes()).hexdigest(),
            )
            for method in ("native", arm) if i % 2 else (arm, "native"):
                if time.monotonic() - start > 235:
                    record(**meta, method=method, error="budget")
                    continue

                def score(run):
                    run.cache = cache
                    if method == "native":
                        p = predict(run, x, q, y, metric, adapt=False)[0]
                        stats = {}
                    elif matches:
                        from .record_match import timed

                        p, stats = timed(run, x, q, y, metric, pool)
                    elif block:
                        from .specialist_pool import projected

                        p, stats = projected(run, x, q, y, metric, pool)
                    elif joint:
                        from .specialist_pool import packed

                        p, stats = packed(run, x, q, y, metric, pool, streams=streams, isolated=isolated)
                    elif sparse:
                        from .companion import dual

                        outputs, stats = dual(run, x, q, y, metric, thin=True)
                        p = outputs["asymmetric"]
                    else:
                        p, stats = infer(run, x, q, y, metric, pool, pack)
                    return dict(**loss_metrics(p, v, y, metric), **stats)

                measure(dict(**meta, method=method), score, repeats=20 if sparse or joint else 5)


if __name__ == "__main__":
    tasks = [
        t
        for t in json.loads((ROOT / "tabarena_manifest.json").read_text())["tasks"]
        if t["eligible"] and t["dataset_name"] in PILOT
    ]
    joint = "--jointpool" in sys.argv
    if joint:
        sys.argv.remove("--jointpool")
    pack = "--packed" in sys.argv
    if pack:
        sys.argv.remove("--packed")
    sparse = "--sparse" in sys.argv
    if sparse:
        sys.argv.remove("--sparse")
    if len(sys.argv) > 1:
        case(tasks[int(sys.argv[1])], pack, sparse, joint)
    else:
        for i, t in enumerate(tasks):
            try:
                subprocess.run(
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "experiments.imputation.overlap",
                        str(i),
                        *(["--jointpool"] if joint else []),
                        *(["--sparse"] if sparse else []),
                        *(["--packed"] if pack else []),
                    ],
                    timeout=290,
                    check=True,
                )
            except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
                record(
                    dataset=t["dataset_name"],
                    method="matchtime"
                    if os.getenv("IMPUTE_MATCHTIME")
                    else "blocktime"
                    if os.getenv("IMPUTE_BLOCKTIME")
                    else "isolated"
                    if joint and os.getenv("IMPUTE_ISOLATED")
                    else "streams"
                    if joint and os.getenv("IMPUTE_STREAMS")
                    else "jointpool"
                    if joint
                    else "sparse_warm"
                    if sparse
                    else "packed"
                    if pack
                    else "overlap",
                    error=type(exc).__name__,
                )
