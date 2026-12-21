"""Resolve ISO date text from observed training fields before downstream prediction."""

import hashlib
import json
import os
import signal

import pandas as pd


def dates(train):
    selected = []
    for col in train.select_dtypes(exclude="number"):
        v = train[col].dropna()
        if len(v) < 64 or v.nunique() < 16:
            continue
        values = v.astype(str)
        if (
            values.str.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}").all()
            and pd.to_datetime(values, format="%Y-%m-%d", errors="coerce").notna().all()
        ):
            selected.append(col)
    return selected


def encode(frame, cols):
    z = frame.copy()
    for c in cols:
        value = frame[c].astype("string")
        valid = value.str.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}").fillna(False)
        days = pd.to_datetime(value.where(valid), format="%Y-%m-%d", errors="coerce")
        z[c] = (days - pd.Timestamp("1970-01-01")).dt.days.astype(float)
    return z


def predict(run, x, q, y, metric, pool):
    from .record_match import path, policy

    if metric == "rmse" or path(x.isna(), q.isna(), y.nunique()) != "small":
        return policy(run, x, q, y, metric, pool)
    cols = dates(x)
    if not cols:
        return policy(run, x, q, y, metric, pool)
    return policy(run, encode(x, cols), encode(q, cols), y, metric, pool)


def case(t, pool, warm=False, selection=False):
    from .common import measure, record
    from .record_match import path, policy
    from .rq2 import EXTRA, SHIFTS, load, loss_metrics, mask
    from .specialist import predict as single

    a, b, y, v, sha = load(t)
    metric = t["official_metric"]
    cache = {}
    for seed in range(1 if warm else 3):
        for i, (left, right) in enumerate(SHIFTS + EXTRA):
            if left == right == "original":
                continue
            signal.alarm(290)
            x = mask(a, a, left, seed)
            q = mask(a, b, right, seed + 1000)
            meta = dict(
                dataset=t["dataset_name"],
                shift=left + "-" + right,
                seed=seed,
                split=sha,
                mask=hashlib.sha256(x.isna().values.tobytes() + q.isna().values.tobytes()).hexdigest(),
            )
            if selection:
                from .selection_bias import measure_case

                measure_case(meta, cache, x, q, y, v, metric, pool)
                signal.alarm(0)
                continue
            if path(x.isna(), q.isna(), y.nunique()) != "small" or not dates(x):
                record(**meta, method="preserve", replay="record_match")
                signal.alarm(0)
                continue

            if warm:
                order = ["native", "native_calendar", "calendar"]
                for method in order[i % 3 :] + order[: i % 3]:

                    def timed(run):
                        run.cache = cache
                        info = {}
                        if method == "calendar":
                            p, info = predict(run, x, q, y, metric, pool)
                        else:
                            cols = dates(x) if method == "native_calendar" else []
                            a1, b1 = (encode(x, cols), encode(q, cols)) if cols else (x, q)
                            p = single(run, a1, b1, y, metric, adapt=False)[0]
                        return dict(**loss_metrics(p, v, y, metric), **info)

                    measure(dict(**meta, method=method), timed, repeats=20)
                signal.alarm(0)
                continue

            def score(run):
                run.cache = cache
                old, old_info = policy(run, x, q, y, metric, pool)
                new, new_info = predict(run, x, q, y, metric, pool)
                cols = dates(x)
                raw = single(run, x, q, y, metric, adapt=False)[0]
                norm = single(run, encode(x, cols), encode(q, cols), y, metric, adapt=False)[0]
                return dict(
                    variants={
                        k: loss_metrics(p, v, y, metric)
                        for k, p in dict(
                            original=old, calendar=new, native=raw, native_calendar=norm
                        ).items()
                    },
                    converted=len(cols),
                    peer_peak=max(old_info.get("peer_peak", 0), new_info.get("peer_peak", 0)),
                )

            measure(dict(**meta, method="calendar_peer"), score, repeats=0)
            signal.alarm(0)


if __name__ == "__main__":
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    from .common import ROOT
    from .rq2 import PILOT

    selection = bool(os.getenv("BATCH_SELECTION"))

    tasks = [
        t
        for t in json.loads((ROOT / "tabarena_manifest.json").read_text())["tasks"]
        if t["eligible"]
        and (t["dataset_name"] not in PILOT if selection else t["official_metric"] != "rmse")
    ]
    if len(tasks) != (26 if selection else 27):
        raise ValueError("Unexpected panel")
    task_id = os.getenv("DATE_WARM")
    if task_id:
        tasks = [t for t in tasks if t["task_id"] == int(task_id)]
        if len(tasks) != 1:
            raise ValueError("Expected one timing task")
    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as pool:
        for t in tasks:
            case(t, pool, warm=bool(task_id), selection=selection)
