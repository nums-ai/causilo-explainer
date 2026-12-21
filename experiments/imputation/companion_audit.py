"""Timing audit and optimistic column-selection limits on the development cases."""

from pathlib import Path

import numpy as np
import pandas as pd

from .fixed_report import KEYS
from .paired import KEY, read


def latency(root, track="sparse_warm"):
    d = read(root, track)
    block = track == "blocktime"
    if block:
        original = read(root, "isolated")
        keys = original.loc[original.action.eq("project"), KEYS]
        if len(keys) != 13 or len(d) != 26 or set(d.method) != {"blocktime", "native"}:
            raise ValueError("Missing projected masks")
        for method in ("native", "blocktime"):
            if (
                not d[d.method.eq(method)]
                .set_index(KEYS)
                .index.sort_values()
                .equals(keys.set_index(KEYS).index.sort_values())
            ):
                raise ValueError("Changed projected masks")
        kept = original.loc[~original.set_index(KEYS).index.isin(keys.set_index(KEYS).index)].copy()
        kept.loc[kept.method.eq("isolated"), "method"] = track
        d = pd.concat([kept, d])
        print("Cross-job sensitivity with 51 unchanged masks")
    if len(d) != 128 or d.warm_seconds.map(len).ne(20).any():
        raise ValueError("Missing timing")
    measured = d[d.method.eq(track)].set_index(KEYS).sort_index()
    native = d[d.method.eq("native")].set_index(KEYS).sort_index()
    if len(measured) != 64 or not measured.index.equals(native.index) or not measured.index.is_unique:
        raise ValueError("Unpaired measurements")
    original = read(root, "hybrid").query("method=='native'").set_index(KEYS).loc[native.index]
    np.testing.assert_allclose(native.loss, original.loss, rtol=1e-5, atol=1e-7)
    peer = read(root, "companion_down").set_index(KEYS).loc[native.index]
    thin = read(root, "sparse_down").dropna(subset=["variants"]).set_index(KEYS)
    prior = peer.variants.map(lambda v: v["equal"]["loss"])
    changed = measured.action.eq("half")
    if changed.sum() != 16 or not measured.index.get_level_values("seed").isin([0]).all():
        raise ValueError("Unexpected masks")
    prior.loc[changed] = thin.loc[measured.index[changed], "variants"].map(
        lambda v: v["asymmetric"]["loss"]
    )
    if track in ("jointpool", "streams", "isolated", "blocktime", "matchtime"):
        projected = read(root, "specialized_down").dropna(subset=["variants"]).set_index(KEYS)
        seen = projected.index.intersection(measured.index)
        if len(seen) != 51:
            raise ValueError("Unexpected projection count")
        prior.loc[seen] = projected.loc[seen, "variants"].map(lambda v: v["half"]["loss"])
        print("affected rows", measured.affected.sum(), "max calls", measured.calls.max())
    if block or track == "matchtime":
        lookup = read(root, "blockpeer_down").dropna(subset=["variants"]).set_index(KEYS)
        match = lookup.index.intersection(measured.index)
        if len(match) != 13:
            raise ValueError("Invalid block count")
        prior.loc[match] = lookup.loc[match, "variants"].map(lambda v: v["light"]["loss"])
        print(
            "block subset p95",
            *[np.quantile(np.stack(f.loc[match, "warm_seconds"]), 0.95) for f in (measured, native)],
        )
    if track == "matchtime":
        frozen = read(root, "matches_down").dropna(subset=["variants"]).set_index(KEYS)
        active = frozen.index.intersection(measured.index)
        if not active.sort_values().equals(measured.index[measured.votes.gt(0)].sort_values()):
            raise ValueError("Different activation")
        prior.loc[active] = frozen.loc[active, "variants"].map(lambda v: v["strict"]["loss"])
    print("max relative loss drift", abs(measured.loss / prior - 1).max())
    np.testing.assert_allclose(measured.loss, prior, rtol=1e-5, atol=1e-7)
    if not measured.groupby("dataset").size().eq(8).all():
        raise ValueError("Unbalanced panel")

    def samples(table):
        w = np.stack(table.warm_seconds)
        if not np.all(np.isfinite(w) & (w > 0)):
            raise ValueError("Invalid timings")
        return w.reshape(8, -1)

    a, b = samples(measured), samples(native)
    print(
        "warm p95",
        np.quantile(a, 0.95),
        np.quantile(b, 0.95),
        np.quantile(a, 0.95) / np.quantile(b, 0.95),
    )
    draws = np.random.default_rng(42).integers(8, size=(10000, 8))
    ratios = []
    for ids in np.array_split(draws, 100):
        p, q = (np.quantile(w[ids], 0.95, axis=(1, 2)) for w in (a, b))
        ratios.extend(p / q)
    print("dataset bootstrap", np.quantile(ratios, [0.025, 0.975]))
    print("seed zero gain", (1 - measured.loss / native.loss).mean())
    for f in [measured, native]:
        print(
            "first p95, max, median fit, peak",
            f.seconds.quantile(0.95),
            f.seconds.max(),
            f.fit.median(),
            f.peak.max(),
        )
    print(measured.groupby("action")[["calls", "warm_p95"]].mean())


def columns(root):
    base = read(root, "contrast_open")
    d = read(root, "precision_open").merge(
        base, on=KEY + ["table", "mask", "device"], validate="one_to_one"
    )
    if len(d) != 90:
        raise ValueError("Unpaired scores")
    rows = []
    for r in d.itertuples():
        if r.nominal_x != r.nominal_y:
            raise ValueError("Changed column types")
        values = {**r.per_column_x, **r.per_column_y}
        if len(values) != 6 or len({tuple(sorted(v)) for v in values.values()}) != 1:
            raise ValueError("Different columns")
        for c in values["base"]:
            metric = "accuracy" if int(c) in r.nominal_x else "nrmse"
            scores = [v[c] for v in values.values()]
            rows.append(
                (
                    r.dataset,
                    r.shift,
                    r.seed,
                    metric,
                    max(scores) if metric == "accuracy" else min(scores),
                )
            )
    by_case = pd.DataFrame(rows, columns=KEY + ["metric", "limit"]).groupby(KEY + ["metric"]).mean()
    print("column hindsight", by_case.groupby(["shift", "metric"]).agg(["mean", "size"]))


if __name__ == "__main__":
    r = Path("experiments/runs")
    import sys

    if "--matchtime" in sys.argv:
        latency(r, "matchtime")
        sys.exit(0)
    if "--blocktime" in sys.argv:
        latency(r, "blocktime")
        sys.exit(0)
    if "--isolated" in sys.argv:
        latency(r, "isolated")
        sys.exit(0)
    if "--streams" in sys.argv:
        latency(r, "streams")
        sys.exit(0)
    elif "--jointpool" in sys.argv:
        latency(r, "jointpool")
        sys.exit(0)
    if list(r.glob("sparse_warm-*/report.json")):
        latency(r)
    if list(r.glob("precision_open-*/report.json")):
        columns(r)
