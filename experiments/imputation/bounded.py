"""Frozen experimental wide-table entry point. Never accepts downstream labels."""

import os
import time

import numpy as np

from .common import Run
from .compact import refine
from .interaction import binary
from .neighborhood import small_trees


def shared_gaps(q):
    """Project only if incomplete rows share a repeated, nontrivial mask."""
    missing = q.isna().to_numpy()
    rows = missing[missing.any(axis=1)]
    if len(rows) < max(2, 0.1 * len(q)):
        return None
    if 2 <= rows[0].sum() < q.shape[1] and (rows == rows[0]).all():
        return rows[0]
    return None


def reconstruct(x, q, *, seconds=55.0, run=None, project=False, reverse=False, boost=False, guard=False):
    """Return a completed query and diagnostics. The runner enforces process deadlines."""
    if not 0 < seconds <= 290:
        raise ValueError("Expected positive seconds <=290")
    if x.empty or q.empty or not x.columns.is_unique or not x.columns.equals(q.columns):
        raise ValueError("Expected matching nonempty frames with unique columns")
    if x.isna().all().any():
        raise ValueError("No training observations")
    run = Run() if run is None else run
    start = time.perf_counter()
    stop = start + seconds
    device = os.getenv("IMPUTE_DEVICE", "cuda")
    meta = dict(tfm_targets=0, tfm_queries=0, trees=0, fallback=None)
    if not q.isna().to_numpy().any():
        out = q.copy()
        meta["route"] = "identity"
    elif seconds < 5 or len(x.columns) < 2:
        out = run.complete(x, q, "median")[1]
        meta.update(route="median", fallback="limited_budget_or_width")
    elif not len(x.select_dtypes(include="number").columns) and all(x[c].nunique() == 2 for c in x):
        meta["route"] = "binary_interaction"
        try:
            exclude = shared_gaps(q) if project or reverse else None
            if exclude is not None:
                meta.update(route="binary_projected", excluded=int(exclude.sum()))
            if reverse and exclude is None:
                from .propagate import binary as propagate

                variants, info = propagate(x, q, device, stop, reverse=True)
                out = variants["quarter"]
                meta["route"] = "binary_reverse"
            else:
                variants, info = binary(x, q, device, stop, exclude=exclude)
                out = variants["rare"]
            meta.update(info)
        except TimeoutError:
            out = run.complete(x, q, "median")[1]
            meta["fallback"] = "median_no_checkpoint"
    elif boost and seconds >= 55 and len(x.select_dtypes(include="number").columns) >= 2:
        from .mixed_dense import solve

        variants, info = solve(run, x, q, device, start, guard=guard)
        out = variants["blended"]
        meta.update(route="mixed_boost", **info)
        if info["tfm_targets"] < 128:
            meta["fallback"] = "base_on_unselected_cells"
    else:
        meta["route"] = "mixed_regression"
        initial, count = small_trees(x, q, min(stop, start + 16), sparse_fallback="median")
        base = initial["trees"]
        meta.update(trees=count, base_seconds=time.perf_counter() - start)
        if len(x.select_dtypes(include="number").columns) < 2 or time.perf_counter() + 10 >= stop:
            out = base
            meta["fallback"] = "base_only"
        else:
            out, n, cells = refine(
                run, x, q, base, stop - 10, share=True, max_targets=128, max_features=48, max_queries=512
            )
            meta.update(tfm_targets=n, tfm_queries=cells)
            if n < 128:
                meta["fallback"] = "base_on_unselected_cells"
    if not out.columns.equals(q.columns) or not out.index.equals(q.index) or out.isna().to_numpy().any():
        raise ValueError("Incomplete output or schema mismatch")
    for c in q:
        ok = q[c].notna()
        np.testing.assert_array_equal(out.loc[ok, c].to_numpy(), q.loc[ok, c].to_numpy())
    elapsed = time.perf_counter() - start
    meta.update(
        model_seconds=elapsed,
        budget_seconds=seconds,
        over_budget=elapsed > seconds,
        calls_used=run.calls,
        observed_preserved=True,
    )
    return out, meta
