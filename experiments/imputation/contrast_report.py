"""Measure within-case variation in predictor effects. For post-hoc analysis only."""

from pathlib import Path

import numpy as np
import pandas as pd

from .paired import KEY, read
from .router_report import joined


def columns(root):
    data = read(root, "contrast_open")
    key = KEY + ["table", "device", "mask"]
    baseline = read(root, "ablation")
    pairs = data.merge(baseline, on=key, validate="one_to_one", suffixes=("", "_before"))
    assert len(pairs) == 90
    rows = []
    for row in pairs.itertuples():
        for j, score in row.per_column["contrast"].items():
            old = row.per_column["base"][j]
            metric = "accuracy" if int(j) in row.nominal else "nrmse"
            rows.append(
                (
                    row.dataset,
                    row.shift,
                    row.seed,
                    int(j),
                    metric,
                    old,
                    score,
                    max(old, score) if metric == "accuracy" else min(old, score),
                )
            )
        for metric in ("accuracy", "nrmse"):
            old = row.variants["base"][metric]
            if old is not None:
                assert np.isclose(old, row.variants_before["batch4"][metric], atol=1e-5)
    frame = pd.DataFrame(rows, columns=KEY + ["column", "metric", "base", "contrast", "oracle"])
    print(len(frame), "mean model seconds", data.contrast_seconds.mean())
    for name, group in frame.groupby("metric"):
        p = group.groupby(KEY)[["base", "contrast", "oracle"]].mean()
        print(name, len(group), p.groupby("shift").mean())
        bycol = group.groupby(["dataset", "column"])[["contrast", "base"]].mean()
        delta = (bycol.contrast - bycol.base) * (1 if name == "accuracy" else -1)
        print("best", delta.nlargest(4), "worst", delta.nsmallest(4))


def buckets(root):
    data = read(root, "contrast_down_retry")
    ref = read(root, "hybrid")
    router = read(root, "router")
    controls = joined(router[router.dataset.isin(ref.dataset)], ref).reset_index()
    pairs = controls.merge(data, on=KEY + ["split", "device", "mask"], validate="one_to_one")
    assert len(pairs) == 192
    scores = []
    details = []
    for row in pairs.itertuples():
        reg = row.variants["router"]["metric"] == "rmse"
        raw = pd.DataFrame(row.buckets).T
        n = raw.rows.sum()
        factor = 1 / 2 if reg else 1
        old = (raw.before.sum() / n) ** factor
        new = (raw.after.sum() / n) ** factor
        oracle = (raw[["before", "after"]].min(axis=1).sum() / n) ** factor
        assert np.isclose(old, row.loss, rtol=1e-5)
        assert np.isclose(new, row.variants["contrast"]["loss"], rtol=1e-5)
        scores.append(
            (row.dataset, row.shift, 1 - old / row.native, 1 - new / row.native, 1 - oracle / row.native)
        )
        for label, b in raw.iterrows():
            details.append(
                (
                    row.dataset,
                    label,
                    reg,
                    b.rows,
                    b.wins,
                    (b.before - b.after) / n / row.native ** (1 / factor),
                )
            )
    cases = pd.DataFrame(scores, columns=["dataset", "shift", "router", "contrast", "oracle"])
    print(
        cases.groupby("shift").mean(numeric_only=True),
        cases.groupby("dataset").mean(numeric_only=True).mean(),
    )
    byrow = pd.DataFrame(details, columns=["dataset", "bucket", "reg", "rows", "wins", "delta"])
    summary = byrow.groupby(["reg", "bucket"])[["rows", "wins", "delta"]].sum()
    summary["win_fraction"] = summary.wins / summary.rows
    print(summary)
    print(
        "extra seconds",
        data.contrast_seconds.mean(),
        "first warm p95",
        data.warm_seconds.str[0].quantile(0.95),
    )


if __name__ == "__main__":
    root = Path("experiments/runs")
    for track, fn in [("contrast_open", columns), ("contrast_down_retry", buckets)]:
        if list(root.glob(track + "-*/report.json")):
            fn(root)
