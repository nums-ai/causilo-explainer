"""Compare latent predictions with verified scores under identical masks."""

from pathlib import Path

import pandas as pd

from .paired import KEY, interval, read
from .router_report import joined


def compare(prefix="latent"):
    root = Path("experiments/runs")
    open_track = (
        prefix + "_open_retry"
        if list(root.glob(prefix + "_open_retry-*/report.json"))
        else prefix + "_open"
    )
    if list(root.glob(open_track + "-*/report.json")):
        d = read(root, open_track)
        baseline = read(root, "fast").query("method=='batch8'")
        keys = KEY + ["device", "table", "mask"]
        pairs = d.dropna(subset=["variants"]).merge(baseline, on=keys, validate="one_to_one")
        print("RQ1", len(pairs), "/90", pairs.seconds_x.mean())
        for arm in pairs.variants.iloc[0]:
            out = pd.DataFrame([row[arm] for row in pairs.variants])
            print(arm, out.groupby(pairs["shift"])[["nrmse", "accuracy"]].mean())
    if prefix in (
        "em",
        "consensus",
        "specialized",
        "blockpeer",
        "arithmetic",
        "dropout",
        "matches",
        "second",
        "exclude",
        "complement",
    ):
        from .consensus_report import compare as replay

        if list(root.glob(prefix + "_down-*/report.json")):
            replay(root, prefix + "_down")
        return
    if prefix in ("basis", "prior"):
        from .basis_report import downstream

        if list(root.glob(prefix + "_down-*/report.json")):
            downstream(root, prior=prefix == "prior")
        return
    track = "contrast_down_retry" if prefix == "contrast" else prefix + "_down"
    if list(root.glob(track + "-*/report.json")):
        d = read(root, track)
        ref = read(root, "hybrid")
        router = read(root, "router")
        old = joined(router[router.dataset.isin(ref.dataset)], ref).reset_index()
        keys = KEY + ["device", "split", "mask"]
        p = old.merge(d.dropna(subset=["variants"]), on=keys, validate="one_to_one").set_index(KEY)
        print("RQ2", len(p), "/192", p.seconds_y.mean())
        results = pd.DataFrame({k: p.variants.map(lambda v: v[k]["loss"]) for k in p.variants.iloc[0]})
        print("reference replay drift", (results.router / p.loss - 1).abs().max())
        results["oracle"] = results.min(axis=1).clip(upper=p.native)
        for k in results:
            g = 1 - results[k] / p.native
            print(
                k,
                interval(g),
                int((g < -0.01).sum()),
                int((g < -0.05).sum()),
                int((g.groupby("dataset").mean() > 0).sum()),
            )
        print((1 - results.div(p.native, axis=0)).groupby("shift").mean())


if __name__ == "__main__":
    import sys

    compare(*sys.argv[1:])
