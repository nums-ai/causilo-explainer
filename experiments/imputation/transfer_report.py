"""Audit coverage, matched controls and first-split timing for natural-gap transfer."""

from pathlib import Path

import numpy as np

from .fixed_report import KEYS
from .paired import interval, read


def compare(frame, shift):
    expected = 10 if shift == "natural" else 6
    d = frame[frame["shift"] == shift]
    cases = d.pivot(index=KEYS, columns="method", values="loss")
    methods = ["native", "protected", "median", "indicator"]
    if shift == "panel":
        methods.append("qdmac_causilo")
    print(shift, len(d), "scores", len(cases.dropna()), "/", expected * 5, "complete")
    if (
        len(cases) != expected * 5
        or set(cases.columns) != set(methods)
        or cases.isna().any().any()
        or (cases.native <= 0).any()
    ):
        raise ValueError("Invalid coverage or denominator")
    if not cases.groupby("dataset").size().eq(5).all() or not d.seed.isin(range(20, 25)).all():
        raise ValueError("Invalid seeds")
    fixed = ["native", "median", "indicator"]
    best = cases[fixed].div(cases.native, axis=0).groupby("dataset").mean().mean().idxmin()
    oracle = cases[fixed + ["protected"]].min(axis=1)
    g = 1 - cases.protected / cases.native
    print(
        "gain",
        interval(g),
        "harms",
        int((g < -0.01).sum()),
        int((g < -0.05).sum()),
        "wins",
        int((g.groupby("dataset").mean() > 0).sum()),
    )
    print("per dataset", g.groupby("dataset").mean().round(6).to_dict())
    print("best fixed", best, interval(1 - cases.protected / cases[best].replace(0, np.nan)))
    print(
        "regret",
        interval((cases.protected - oracle) / oracle.replace(0, np.nan)),
        "zero",
        int((oracle == 0).sum()),
    )
    if "qdmac_causilo" in methods:
        print("aligned", interval(1 - cases.protected / cases.qdmac_causilo.replace(0, np.nan)))
    warm = []
    for method in ("native", "protected"):
        selected = d[d.method.eq(method)]
        part = selected[selected.seed.eq(20)].sort_values("dataset")
        w = np.stack(part.warm_seconds)
        if w.shape != (expected, 20) or not (np.isfinite(w) & (w > 0)).all():
            raise ValueError("Invalid timing panel")
        warm.append(w)
        print(
            method,
            "p95 warm, first, fit, calls, peak",
            np.quantile(w, 0.95),
            selected.seconds.quantile(0.95),
            selected.fit.median(),
            selected.calls.max(),
            selected.peak.max(),
        )
    a, b = warm
    ratios = []
    for idx in np.array_split(np.random.default_rng(42).integers(expected, size=(10000, expected)), 100):
        ratios.extend(np.quantile(b[idx], 0.95, axis=(1, 2)) / np.quantile(a[idx], 0.95, axis=(1, 2)))
    print(
        "ratio", np.quantile(b, 0.95) / np.quantile(a, 0.95), "CI", np.quantile(ratios, [0.025, 0.975])
    )


if __name__ == "__main__":
    results = read(Path("experiments/runs"), "transfer")
    if "error" in results and results.error.notna().any():
        print(results[results.error.notna()][["dataset", "error"]])
        raise ValueError("Failures")
    if results.device.unique().tolist() != ["NVIDIA H100 80GB HBM3"] or not np.allclose(
        results.loss, results.official
    ):
        raise ValueError("Unexpected device or official scores")
    for shift in ("natural", "panel"):
        compare(results, shift)
