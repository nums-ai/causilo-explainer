"""Specialize the primary model for one missing subset while retaining a full peer."""

import numpy as np

from .companion import dual, thin_context
from .consensus import combine
from .cover_down import importance, plan
from .specialist import predict


def estimate(run, x, q, y, metric, *, arithmetic=False):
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
    if arithmetic:
        from .arithmetic import transform

        train_aug, query_aug = transform(x, q, y, metric != "rmse")
        info["expressions"] = len(train_aug.columns) - len(x.columns)
        if info["expressions"]:
            base = predict(run, train_aug, query_aug, y, metric, adapt=False)[0]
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


def block_peer(run, x, q, y, metric, *, expanded=False):
    """Supplement the projected group only. No query labels or shift IDs."""
    from .companion import supervised
    from .latent_down import reference
    from .shortcut import route

    action, cols = route(x.isna(), q.isna())
    out_of_bounds = len(x) > 40000 or len(q) > 20480 if expanded else max(len(x), len(q)) > 8192
    if action != "project" or out_of_bounds or x.shape[1] > 64:
        raise ValueError("Outside block pilot")
    rows = q.iloc[:, cols].isna().all(axis=1).to_numpy()
    primary = reference(run, x, q, y, metric)
    other = supervised(run, x.iloc[:, ~cols], q.iloc[rows, ~cols], y, metric)
    result = {"original": primary}
    for name, w in (("light", 0.25), ("equal", 0.5), ("replace", 1.0)):
        value = primary.copy()
        if metric == "rmse":
            value[rows] += w * (other - value[rows])
        else:
            value[rows] = combine(value[rows], other, np.unique(y, return_counts=True)[1], w)["logpool"]
        result[name] = value
    return result, dict(affected=int(rows.sum()))


def additional_groups(train, missing, weights):
    """Keep the first projection intact and allocate residual coverage once."""
    groups = plan(train, missing, weights, limit=1)
    if not groups:
        return []
    first = groups[0][1]
    for cols, rows in plan(train, missing, weights, limit=2):
        new = rows & ~first
        if new.mean() >= 0.05:
            groups.append((cols, new))
    return groups


def second(run, x, q, y, metric):
    """Reuse both control predictions and change only newly covered queries."""
    from .companion import supervised
    from .overlap import batched
    from .shortcut import route

    missing = q.isna()
    diffuse = route(x.isna(), missing)[0] == "half"
    train = thin_context(x, missing)[0] if diffuse else x
    other = supervised(run, train, q, y, metric)
    groups = additional_groups(x.isna(), missing, importance(x, y, metric))
    jobs = [(x.columns, np.ones(len(q), bool), x, y)]
    for cols, rows in groups:
        kept = x.columns.delete(cols)
        a = thin_context(x[kept], missing.loc[rows, kept])[0] if diffuse else x[kept]
        jobs.append((kept, rows, a, y))
    base, *partial = batched(run, jobs, q, metric)
    w = 0.75 if diffuse else 0.5

    def pool(a, b):
        if metric == "rmse":
            return a + w * (b - a)
        return combine(a, b, np.unique(y, return_counts=True)[1], w)["logpool"]

    old = pool(base, other)
    if partial:
        first = groups[0][1]
        old[first] = 0.5 * (old[first] + pool(partial[0], other[first]))
    replacement = old.copy()
    added = 0
    if len(partial) > 1:
        rows = groups[1][1]
        replacement[rows] = pool(partial[1], other[rows])
        added = int(rows.sum())
    return dict(original=old, half=(old + replacement) / 2, full=replacement), dict(
        added=added, contexts=len(jobs)
    )


def projected(run, x, q, y, metric, pool):
    """Time the projected primary batch alongside a separate reduced peer."""
    from .overlap import batched
    from .shortcut import route

    action, cols = route(x.isna(), q.isna())
    if action != "project" or max(len(x), len(q)) > 8192 or x.shape[1] > 64:
        raise ValueError("Outside timing pilot")
    rows = q.iloc[:, cols].isna().all(axis=1).to_numpy()
    kept = x.columns[~cols]
    future = pool.submit(peer_job, x[kept], q.loc[rows, kept], y, metric, False)
    jobs = [(kept, rows, x[kept], y)]
    if not rows.all():
        jobs.append((x.columns, ~rows, x, y))
    first, *rest = batched(run, jobs, q, metric)
    peer, fit, calls, peak = future.result()
    run.fit += fit
    run.calls += calls
    out = np.empty((len(q), *first.shape[1:]))
    if rest:
        out[~rows] = rest[0]
    if metric == "rmse":
        out[rows] = first + 0.25 * (peer - first)
    else:
        out[rows] = combine(first, peer, np.unique(y, return_counts=True)[1], 0.25)["logpool"]
    return out, dict(action=action, affected=int(rows.sum()), peer_peak=peak)
