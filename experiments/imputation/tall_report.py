"""Paired comparisons for restricted-context predictions on tall tables."""

from pathlib import Path

import numpy as np
import pandas as pd

from .fixed_report import KEYS
from .paired import interval, read


def main(root, *, ordered=False, match=False, full=False):
    trial = read(root, "tall_peer")
    if "error" in trial and trial.error.notna().any():
        print(trial[trial.error.notna()][["dataset", "error"]])
    repair = read(root, "tall_repair")
    keys = [k for k in KEYS if k != "device"]
    failed = trial.loc[trial.error.notna()].set_index(keys)
    if len(failed) != 6 or not repair.set_index(keys).index.sort_values().equals(
        failed.index.sort_values()
    ):
        raise ValueError("Retry must only cover original failed masks")
    trial = pd.concat([trial, repair])
    d = trial.dropna(subset=["variants"]).set_index(KEYS)
    if len(d) != 30 or not d.index.is_unique or not d.groupby("dataset").size().eq(6).all():
        raise ValueError("Incomplete comparison")
    if ordered or match or full:
        other = read(root, "tall_full" if full else "tall_match" if match else "ordered_peer").set_index(
            KEYS
        )
        if not other.index.sort_values().equals(d.index.sort_values()):
            raise ValueError("Mismatched tall controls")
        if full:
            if not other.calls.eq(2).all() or not other.context.gt(6144).all():
                raise ValueError("Expected two full-context predictions")
            f = other.loc[d.index].variants.map(lambda v: v["equal"]["loss"])
            sampled = d.variants.map(lambda v: v["equal"]["loss"])
            print("full vs sampled", interval(1 - f / sampled))
        d = other.loc[d.index]
    native = read(root, "generalize").query("method=='native'").set_index(KEYS).loc[d.index]
    np.testing.assert_allclose(
        d.variants.map(lambda v: v["base"]["loss"]), native.loss, rtol=1e-5, atol=1e-7
    )
    prior = read(root, "router").set_index(KEYS).loc[d.index]
    for k, key in [("native", "native"), ("adaptive", "adaptive")]:
        idx = prior.replay.eq(k)
        prior.loc[idx, "loss"] = (
            read(root, "generalize").query("method==@key").set_index(KEYS).loc[prior.index[idx], "loss"]
        )
    if prior.loss.isna().any():
        raise ValueError("No policy baseline")
    gains = pd.DataFrame({"router": 1 - prior.loss / native.loss})
    for k in d.variants.iloc[0]:
        loss = d.variants.map(lambda v: v[k]["loss"])
        gains[k] = 1 - loss / native.loss
        print(
            k,
            interval(gains[k]),
            "harms",
            int((gains[k] < -0.01).sum()),
            "vs router",
            interval(1 - loss / prior.loss),
        )
    if match:
        print("vs dual", interval(1 - (1 - gains.equal) / (1 - gains.dual)))
    print(gains.groupby("dataset").mean().round(5))
    print(gains.groupby("shift").mean().round(5))
    print(d.groupby("dataset")[["seconds", "extra_seconds", "calls", "peak"]].max())
    print("warm", d.warm_seconds.str[0].dropna().tolist())


if __name__ == "__main__":
    import sys

    main(
        Path("experiments/runs"),
        ordered="--ordered" in sys.argv,
        match="--match" in sys.argv,
        full="--full" in sys.argv,
    )
