"""Pilot-only evaluation. Oracle outcomes cannot drive any prediction."""

from pathlib import Path

import numpy as np

from .paired import KEY, interval, read
from .router_report import joined


def compare():
    r = Path("experiments/runs")
    ref = read(r, "hybrid")
    router = read(r, "router")
    old = joined(router[router.dataset.isin(ref.dataset)], ref).reset_index()
    d = read(r, "context_shift")
    keys = KEY + ["split", "mask"]
    assert len(old) == 200
    assert not d.duplicated(KEY + ["method"]).any()
    assert len(d[keys].drop_duplicates().merge(old, on=keys, validate="one_to_one")) == 200
    actual = d[d.method.ne("preserve")]
    assert actual.loss.notna().all()
    keys += ["device"]
    for method, g in actual.groupby("method"):
        matched = g[g.seed.eq(0)].merge(ref[ref.method.eq("native")], on=keys, validate="one_to_one")
        assert len(matched) == 16
        print("reference p95", np.quantile(matched.warm_seconds_y.str[0], 0.95))
        print(
            method,
            len(g),
            "max",
            g.seconds.max(),
            "p95 first warm",
            np.quantile(g.warm_seconds.str[0].dropna(), 0.95),
            "calls",
            g.calls.value_counts().to_dict(),
        )
    direct = actual[actual.method.eq("random")]
    weighted = actual[actual.method.eq("weighted")]
    pairs = weighted.merge(direct, on=keys, validate="one_to_one")
    assert len(pairs) == len(direct) == len(weighted)
    for col in ["context", "additional", "calls"]:
        assert pairs[col + "_x"].equals(pairs[col + "_y"])
    print("signals", weighted.groupby("shift").signal_columns.apply(lambda a: (a > 0).sum()))
    print("weights", actual.groupby(["shift", "weight"]).size())
    wide = actual.pivot(index=keys, columns="method", values="loss").reset_index()
    p = old.merge(wide, on=keys, how="left", validate="one_to_one", indicator=True)
    assert p._merge.eq("both").sum() == len(wide)
    p = p.merge(weighted[keys + ["signal_columns"]], on=keys, how="left", validate="one_to_one")
    p = p[p["shift"] != "original-original"].set_index(KEY)
    p["detected"] = p.weighted.where(p.signal_columns.gt(0))
    for method in ["random", "weighted", "detected", "block_cv"]:
        m = p[method].notna()
        print(
            method,
            "applied",
            m.sum(),
            "by shift",
            ((p.loss - p[method]) / p.native).groupby("shift").mean().dropna(),
        )
    print(
        "weighted vs random",
        interval(1 - p.weighted / p.random),
        (1 - p.weighted / p.random).groupby("shift").mean().dropna(),
    )
    for shift, part in pairs.groupby("shift"):
        print(shift, interval(1 - part.set_index(KEY).loss_x / part.set_index(KEY).loss_y))
    p["oracle"] = p[["native", "loss", "weighted", "random", "block_cv"]].min(axis=1)
    p["strict_oracle"] = p[["native", "loss", "random", "block_cv"]].min(axis=1)
    for method in ["loss", "random", "weighted", "detected", "block_cv", "strict_oracle", "oracle"]:
        g = 1 - p[method].fillna(p.loss) / p.native
        print(
            method,
            interval(g),
            "harms",
            int((g < -0.01).sum()),
            int((g < -0.05).sum()),
            "wins",
            int((g.groupby("dataset").mean() > 0).sum()),
        )


if __name__ == "__main__":
    compare()
