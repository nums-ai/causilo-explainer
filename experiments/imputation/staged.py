"""Exploratory follow-up. Cache only the strict selection for a fixed context."""

import time

from .hybrid import adaptive, decision
from .policy import select
from .rq2 import deployment_choice, evaluate


def staged(run, x, q, y, v, metric, selection, *, cheap=False, half=False):
    if decision(x.isna(), q.isna()) != "native":
        return adaptive(run, x, q, y, v, metric, half=half)
    if not x.isna().any().any():
        return dict(selected="native", **evaluate(run, x, q, y, v, metric, "native", 42))
    use = x.notna().any()
    start = time.perf_counter()
    if not selection:
        if cheap:
            method, details = select(
                run,
                x.loc[:, use],
                y,
                metric,
                None,
                42,
                ("native", "median", "indicator"),
                evaluate,
                None,
            )
        else:
            method, details = deployment_choice(run, x.loc[:, use], y, metric)
        selection.update(method=method, details=details)
    elapsed = time.perf_counter() - start
    method = selection["method"]
    a, b = (x, q) if method == "native" else (x.loc[:, use], q.loc[:, use])
    return dict(
        selection_seconds=elapsed,
        **selection["details"],
        **evaluate(run, a, b, y, v, metric, method, 42),
    )
