"""Compare a bounded conditional predictor on long tables to full-context Causilo."""

import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np

from .common import ROOT, measure, record
from .companion import supervised, thin_context
from .rq2 import EXTRA, SHIFTS, load, loss_metrics, mask
from .shortcut import route
from .specialist import predict
from .wide_peer import fuse

PANEL = [
    "bank-marketing",
    "diamonds",
    "credit_card_clients_default",
    "in_vehicle_coupon_recommendation",
    "Amazon_employee_access",
]


def sample(y, reg, cap=6144):
    rng = np.random.default_rng(42)
    idx = rng.permutation(len(y))
    if len(y) <= cap or reg:
        return idx[:cap]
    # Systematic stratification with random tie-breaking and one guaranteed per class.
    order = idx[np.argsort(y.iloc[idx].to_numpy(), kind="stable")]
    _, first = np.unique(y.iloc[order], return_index=True)
    if len(first) > cap:
        raise ValueError("Too many classes")
    rest = np.delete(order, first)
    positions = np.floor(
        (np.arange(cap - len(first)) + 0.5) * len(rest) / max(1, cap - len(first))
    ).astype(int)
    return rng.permutation(np.r_[order[first], rest[positions]])


def forecast(run, x, q, y, metric, *, full=None):
    reg = metric == "rmse"
    action = route(x.isna(), q.isna())[0]
    if action == "project" or len(q) > 20480 or x.shape[1] > 64:
        raise ValueError("Outside pilot scope")
    base = predict(run, x, q, y, metric, adapt=False)[0]
    start = time.perf_counter()
    if full is None:
        full = bool(os.getenv("TALL_FULL"))
    if full and len(x) > 40000:
        raise ValueError("Training budget")
    idx = np.arange(len(x)) if full else sample(y, reg)
    a = x.iloc[idx]
    if action == "half":
        a, _ = thin_context(a, q.isna())
    peer = (
        supervised(run, a, q, y.iloc[idx], metric)
        if full
        else np.concatenate(
            [
                supervised(run, a, q.iloc[i : i + 4096], y.iloc[idx], metric)
                for i in range(0, len(q), 4096)
            ]
        )
    )
    outputs = {"base": base, "peer": peer}
    for k, w in (("light", 0.25), ("equal", 0.5)):
        outputs[k] = base + w * (peer - base) if reg else fuse(base, peer, w)
    if full:
        from .consensus import combine

        outputs["logpool"] = (
            outputs["equal"]
            if reg
            else combine(base, peer, np.unique(y, return_counts=True)[1], 0.5)["logpool"]
        )
    return outputs, dict(action=action, context=len(idx), extra_seconds=time.perf_counter() - start)


def case(t):
    start = time.monotonic()
    a, b, y, v, sha = load(t)
    cache = {}
    metric = t["official_metric"]
    for left, right in SHIFTS[1:5] + EXTRA[:2]:
        x = mask(a, a, left, 0)
        q = mask(a, b, right, 1000)
        meta = dict(
            dataset=t["dataset_name"],
            shift=left + "-" + right,
            seed=0,
            split=sha,
            mask=hashlib.sha256(x.isna().values.tobytes() + q.isna().values.tobytes()).hexdigest(),
            method="full"
            if os.getenv("TALL_FULL")
            else "match"
            if os.getenv("TALL_MATCH")
            else "ordered"
            if os.getenv("ORDERED_PEER")
            else "tall",
        )
        if time.monotonic() - start > 240:
            record(**meta, error="budget")
            continue

        def score(run):
            run.cache = cache
            if os.getenv("TALL_MATCH"):
                from .tall_match import forecast as match_forecast

                outputs, info = match_forecast(run, x, q, y, metric)
            elif os.getenv("ORDERED_PEER"):
                from .ordered_peer import forecast as ordered

                outputs, info = ordered(run, x, q, y, metric)
            else:
                outputs, info = forecast(run, x, q, y, metric)
            return dict(**info, variants={k: loss_metrics(p, v, y, metric) for k, p in outputs.items()})

        measure(meta, score, repeats=int(right == "mcar10"))


if __name__ == "__main__":
    tasks = {
        t["dataset_name"]: t
        for t in json.loads((ROOT / "tabarena_manifest.json").read_text())["tasks"]
        if t["eligible"]
    }
    if len(sys.argv) > 1:
        case(tasks[sys.argv[1]])
    else:
        for name in ["diamonds"] if os.getenv("TALL_REPAIR") else PANEL:
            try:
                subprocess.run(
                    [sys.executable, "-u", "-m", __spec__.name, name], check=True, timeout=290
                )
            except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
                record(
                    dataset=name,
                    method="full"
                    if os.getenv("TALL_FULL")
                    else "match"
                    if os.getenv("TALL_MATCH")
                    else "ordered"
                    if os.getenv("ORDERED_PEER")
                    else "tall",
                    error=type(exc).__name__,
                )
