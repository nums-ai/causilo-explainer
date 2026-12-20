"""Measure centered features against the same-size raw companion on matched inputs."""

from pathlib import Path

import numpy as np

from .fixed_report import KEYS, audit, verified
from .paired import interval, read


def downstream(root, *, prior=False):
    d = read(root, "prior_down" if prior else "basis_down").set_index(KEYS)
    if len(d) != 192 or not d.index.is_unique or d.variants.isna().any():
        raise ValueError("Missing basis results")
    ref = read(root, "companion_down").set_index(KEYS).loc[d.index]
    thin = read(root, "sparse_down").dropna(subset=["variants"]).set_index(KEYS)
    controls = verified(root).set_index(KEYS).loc[d.index]
    original = ref.variants.map(lambda v: v["equal"]["loss"])
    k = "asymmetric" if prior else "equal"
    original.loc[thin.index] = thin.variants.map(lambda v: v[k]["loss"])
    project = d.action.eq("project")
    control = original if prior else controls.native.where(~project, controls.router)
    base = d.variants.map(lambda v: v["original" if prior else "base"]["loss"])
    np.testing.assert_allclose(base, control, rtol=1e-5, atol=1e-7)
    for arm in ["soft", "half", "full"] if prior else ["light", "equal", "peer"]:
        loss = d.variants.map(lambda v: v[arm]["loss"])
        controls["router"] = loss
        report = audit(controls.reset_index())
        print(
            arm,
            report["gain"],
            report["harm1"],
            report["harm5"],
            report["wins"],
            report["expanded_regret"],
        )
        if prior or arm == "equal":
            print("change vs raw", interval(1 - loss / original))
            print((1 - loss / original).groupby("shift").mean())
    print("first warm p95", d.warm_seconds.str[0].quantile(0.95), "peak", d.peak.max())


if __name__ == "__main__":
    import sys

    downstream(Path("experiments/runs"), prior="--prior" in sys.argv)
