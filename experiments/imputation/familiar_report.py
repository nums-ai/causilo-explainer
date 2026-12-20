"""Compare matched familiar-mask arms and carry over verified decisions on other masks."""

from pathlib import Path

import numpy as np
import pandas as pd

from .paired import KEY, interval, read
from .router_report import joined


def compare(track):
    root = Path("experiments/runs")
    prev = read(root, "hybrid" if track in ("familiar", "reorder") else "generalize")
    router = read(root, "router")
    router = router[router.dataset.isin(prev.dataset)]
    old = joined(router, prev).reset_index()
    sample = track == "sampled"
    repair = sample or track == "recovered"
    if repair:
        track = "frozen_group"
    data = read(root, track)
    if repair:
        other = read(root, "recover_group")
        ok = other.dropna(subset=["loss"])
        missed = data[data.error.eq("budget")]
        check = KEY + ["mask", "split", "method"]
        assert len(ok.merge(missed, on=check, validate="one_to_one")) == len(missed) == len(ok) == 7
        data = pd.concat([data[~data.error.eq("budget")], ok], ignore_index=True)
    keys = KEY + ["split", "device", "mask"]
    if sample:
        fresh = read(root, "rank_sample")
        changed = fresh[fresh.method.eq("special")]
        old_rows = data.merge(changed[KEY], on=KEY, validate="one_to_one")
        assert len(fresh) == 200 and not fresh.duplicated(KEY).any()
        assert old_rows.specialized.eq(0).all()
        assert len(changed) == 111 and changed.loss.notna().all()
        print(
            "sample",
            len(changed),
            "completed",
            changed.loss.count(),
            "activated",
            changed.specialized.gt(0).sum(),
        )
        print(changed.groupby("dataset")[["prefix_levels", "levels", "specialized"]].max())
        assert len(old_rows.merge(changed, on=KEY + ["mask", "split"], validate="one_to_one")) == len(
            changed
        )
        data = pd.concat(
            [data[~data.set_index(KEY).index.isin(old_rows.set_index(KEY).index)], changed],
            ignore_index=True,
        )
    complete = data.dropna(subset=["loss"])
    wide = (
        complete.pivot(index=keys, columns="method", values="loss")
        .reset_index()
        .rename(columns={"native": "recheck"})
    )
    p = old.merge(wide, on=keys, how="left", validate="one_to_one", indicator=True)
    n = len(prev.dataset.unique())
    assert len(p) == 25 * n and (p._merge == "both").sum() == len(wide)
    print(
        "matched",
        len(wide),
        "expected",
        25 * n - data.method.eq("preserve").sum() if track == "frozen_group" else 12 * n,
        "preserved",
        data.method.eq("preserve").sum(),
    )
    if "recheck" in p:
        print("max native drift", (p.recheck / p.native - 1).abs().max())
    print("support", complete.groupby("method").specialized.sum())
    if track == "frozen_group" and not sample:
        measured = complete[complete.seed.eq(0)]
        ref = measured.merge(prev[prev.method.eq("native")], on=keys, validate="one_to_one")
        assert len(ref) == len(measured)
        print(
            "seed-zero pooled first warm, n",
            len(ref),
            *[np.quantile(ref[c].str[0], 0.95) for c in ("warm_seconds_x", "warm_seconds_y")],
        )
        print("max seconds", complete.seconds.max(), "peak", complete.peak.max())
    if complete.warm_seconds.map(len).min() > 0:
        warm = complete.groupby("method").warm_seconds.apply(
            lambda s: np.quantile(np.concatenate(s.tolist()), 0.95)
        )
        print("warm samples", warm)
    arms = [c for c in wide if c not in keys]
    if track == "frozen_group":
        preserved = data[data.method.eq("preserve")]
        p = p.merge(
            preserved[KEY + ["mask", "split"]].assign(preserve=True), how="left", validate="one_to_one"
        )
        assert p.preserve.count() == len(preserved)
        assert not (p.preserve.eq(True) & p.special.notna()).any()
        match = ~p.preserve.eq(True)
    else:
        match = p["shift"].isin(["mcar10-mcar10", "mcar30-mcar30", "mar30-mar30", "mcar10-mcar50"])
    for c in arms:
        p.loc[~match, c] = p.loc[~match, "loss"]
    print("coverage", p[arms].count().to_dict(), len(p))
    p = p[p["shift"] != "original-original"].copy()
    p = p.set_index(KEY)
    if track == "frozen_group":
        delta = (p.loss - p.special) / p.native
        print("increment", interval(delta), delta.groupby("shift").mean())
        if delta.notna().all():
            best = p[["loss", "special", "native"]].min(axis=1)
            print("retrospective native/router/special oracle", interval(1 - best / p.native))
            print(
                "zero-best exclusions",
                best.eq(0).sum(),
                "regret",
                interval((p.special - best) / best.where(best > 0)),
            )
    for c in ["loss"] + arms:
        if c in p:
            g = 1 - p[c] / p.native
            print(
                c,
                interval(g),
                g.count(),
                "harm",
                (g < -0.01).sum(),
                (g < -0.05).sum(),
                "wins",
                (g.groupby("dataset").mean() > 0).sum(),
            )
            print(g.groupby("shift").mean())
            print(g.groupby("dataset").mean().round(4).to_dict())


if __name__ == "__main__":
    import sys

    compare(sys.argv[1])
