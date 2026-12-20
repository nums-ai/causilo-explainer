"""Specialize the primary model for one missing subset while retaining a full peer."""

import numpy as np

from .companion import dual, thin_context
from .consensus import combine
from .cover_down import importance, plan
from .specialist import predict


def estimate(run, x, q, y, metric):
    if len(x) > 8192 or x.shape[1] > 64 or len(q) > 8192:
        raise ValueError("Pilot scope")
    preds, info = dual(run, x, q, y, metric, thin=True)
    action = info["action"]
    weight = 0.75 if action == "half" else 0.5

    def mix(p):
        if metric == "rmse":
            return p + weight * (preds["peer"] - p)
        return combine(p, preds["peer"], np.unique(y, return_counts=True)[1], weight)["logpool"]

    base = preds["base"]
    control = mix(base)
    groups = plan(x.isna(), q.isna(), importance(x, y, metric), limit=1)
    projected = base.copy()
    seen = 0
    if groups:
        cols, rows = groups[0]
        kept = x.columns.delete(cols)
        query = q.loc[rows, kept]
        train = x[kept]
        if action == "half":
            train = thin_context(train, query.isna())[0]
        projected[rows] = predict(run, train, query, y, metric, adapt=False)[0]
        seen = int(rows.sum())
    adjusted = mix(projected)
    return dict(
        original=preds["asymmetric"],
        control=control,
        specialized=adjusted,
        half=0.5 * (control + adjusted),
    ), dict(**info, affected=seen)


def prepare(x, missing, y, metric, diffuse):
    jobs = [(x.columns, np.ones(len(missing), bool), x, y)]
    for cols, rows in plan(x.isna(), missing, importance(x, y, metric), limit=1):
        kept = x.columns.delete(cols)
        a = x[kept]
        if diffuse:
            a = thin_context(a, missing.loc[rows, kept])[0]
        jobs.append((kept, rows, a, y))
    return jobs


def peer_job(x, q, y, metric, diffuse):
    import torch

    from .common import Run
    from .companion import supervised

    torch.cuda.reset_peak_memory_stats()
    worker = Run()
    train = thin_context(x, q.isna())[0] if diffuse else x
    peer = supervised(worker, train, q, y, metric)
    torch.cuda.synchronize()
    return peer, worker.fit, worker.calls, torch.cuda.max_memory_allocated()


def packed(run, x, q, y, metric, pool, *, streams=False, isolated=False):
    from .companion import supervised
    from .latent_down import reference
    from .overlap import batched
    from .shortcut import route

    missing = q.isna()
    action = route(x.isna(), missing)[0]
    if action == "project" or len(x) > 8192 or len(q) > 8192 or x.shape[1] > 64:
        return reference(run, x, q, y, metric), dict(action=action, affected=0)
    diffuse = action == "half"
    peer_peak = 0
    if isolated:
        future = pool.submit(peer_job, x, q, y, metric, diffuse)
        jobs = prepare(x, missing, y, metric, diffuse)
        values = batched(run, jobs, q, metric)
        peer, fit, calls, peer_peak = future.result()
        run.fit += fit
        run.calls += calls
    else:
        if streams:
            import torch

            from .common import Run

            worker = Run()
            worker.cache = run.cache.setdefault("stream_models", {})
            if "aux" not in run.cache:
                run.cache["aux"] = torch.cuda.Stream()
            aux = run.cache["aux"]
            aux.wait_stream(torch.cuda.current_stream())

            def execute():
                jobs = prepare(x, missing, y, metric, diffuse)
                with torch.cuda.stream(aux):
                    values = batched(worker, jobs, q, metric)
                    aux.synchronize()
                return jobs, values

            future = pool.submit(execute)
        else:
            future = pool.submit(prepare, x, missing, y, metric, diffuse)
        train = thin_context(x, missing)[0] if diffuse else x
        peer = supervised(run, train, q, y, metric)
        if streams:
            jobs, values = future.result()
            run.fit += worker.fit
            run.calls += worker.calls
        else:
            jobs = future.result()
            values = batched(run, jobs, q, metric)
    base = values[0]
    weight = 0.75 if diffuse else 0.5

    def mix(p, other):
        if metric == "rmse":
            return p + weight * (other - p)
        return combine(p, other, np.unique(y, return_counts=True)[1], weight)["logpool"]

    out = mix(base, peer)
    seen = 0
    if len(jobs) > 1:
        rows = jobs[1][1]
        out[rows] = 0.5 * (out[rows] + mix(values[1], peer[rows]))
        seen = int(rows.sum())
    return out, dict(action=action, affected=seen, peer_peak=peer_peak)
