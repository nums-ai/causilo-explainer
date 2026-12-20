"""Pair protected predictions with earlier losses at the same task, mask and seed."""

from pathlib import Path

import numpy as np

from .fixed_report import KEYS
from .paired import interval, read


def wide(root):
    d = read(root, "wide_peer").set_index(KEYS)
    native = read(root, "generalize").query("method=='native'").set_index(KEYS).loc[d.index]
    if len(d) != 8 or not d.index.is_unique:
        raise ValueError("Missing cases")
    np.testing.assert_allclose(
        d.variants.map(lambda v: v["native"]["loss"]), native.loss, rtol=1e-5, atol=1e-7
    )
    for k in d.variants.iloc[0]:
        d[k] = 1 - d.variants.map(lambda v: v[k]["loss"]) / native.loss
    print(
        d.reset_index()[
            [
                "dataset",
                "shift",
                "seconds",
                "extra_seconds",
                "protected",
                "peer",
                "light",
                "equal",
                "full",
            ]
        ]
        .round(5)
        .to_string(index=False)
    )
    print("max bytes", d.peak.max(), "warm", d.warm_seconds.str[0].dropna().tolist())


def natural(root):
    d = read(root, "protected").set_index(KEYS)
    earlier = read(root, "peer_external").query("shift=='natural'").copy()
    earlier.dataset = earlier.dataset.astype(int)
    if len(d) != 60 or not d.index.is_unique:
        raise ValueError("Incomplete panel")
    old = earlier.set_index(KEYS).loc[d.index]
    np.testing.assert_allclose(
        d.variants.map(lambda v: v["original"]["loss"]), old.loss, rtol=1e-5, atol=1e-7
    )
    for panel, raw in [("holdout", "half"), ("fresh", "fresh")]:
        sub = d.loc[old.panel.eq(panel)].copy()
        native = read(root, raw).query("method=='native'").set_index(KEYS).loc[sub.index]
        np.testing.assert_allclose(
            sub.variants.map(lambda v: v["base"]["loss"]), native.loss, rtol=1e-5, atol=1e-7
        )
        for k in ("original", "safe", "missing"):
            g = sub.variants.map(lambda v: 1 - v[k]["loss"] / v["base"]["loss"])
            print(
                panel,
                k,
                interval(g),
                "harms",
                int((g < -0.01).sum()),
                int((g < -0.05).sum()),
                "wins",
                int((g.groupby("dataset").mean() > 0).sum()),
            )
            sub[k] = g
        print(
            sub.groupby("dataset")[["rows", "gaps", "protected", "original", "safe", "missing"]]
            .mean()
            .round(6)
            .to_string()
        )


if __name__ == "__main__":
    r = Path("experiments/runs")
    if list(r.glob("wide_peer-*/report.json")):
        wide(r)
    if list(r.glob("protected-*/report.json")):
        natural(r)
