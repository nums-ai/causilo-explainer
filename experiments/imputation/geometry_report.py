"""Paired effects of changing the feature map at fixed estimator counts."""

from pathlib import Path

import numpy as np

from .paired import KEY, interval, read


def pair(root, test, baseline, n, extra):
    fields = KEY + ["mask", "device", extra]
    a = read(root, test)
    b = read(root, baseline)
    d = a.merge(b, on=fields, validate="one_to_one", suffixes=("", "_ref"))
    if len(d) != n or len(a) != n or d[["variants", "variants_ref"]].isna().any().any():
        raise ValueError("Incomplete comparison")
    if not d.calls.eq(d.calls_ref).all():
        raise ValueError("Different number of estimator calls")
    return d.set_index(KEY)


def compare(root):
    if list(root.glob("geometry_open-*/report.json")):
        d = pair(root, "geometry_open", "calibration", 90, "table")
        print("mean time", d.seconds.mean(), "peak", d.peak.max())
        for metric in ["nrmse", "accuracy"]:
            v = d.variants.map(lambda s: s["discrete"][metric])
            old = d.variants_ref.map(lambda s: s["discrete"][metric])
            if not v.isna().equals(old.isna()) or v.count() != (90 if metric == "nrmse" else 63):
                raise ValueError("Different coverage")
            print(metric, interval(v - old))
            print((v - old).groupby("dataset").mean().dropna())
    if list(root.glob("geometry_down-*/report.json")):
        d = pair(root, "geometry_down", "cover_down", 192, "split")
        ref = read(root, "hybrid").query("method=='native'").set_index(KEY).loc[d.index]
        if not d[["mask", "device", "split"]].equals(ref[["mask", "device", "split"]]):
            raise ValueError("Unmatched native")
        base = d.variants_ref.map(lambda s: s["router"]["loss"])
        if not np.allclose(base, d.variants.map(lambda s: s["router"]["loss"]), rtol=1e-5):
            raise ValueError("Changed base prediction")
        if not d.projected.eq(d.projected_ref).all():
            raise ValueError("Different coverage")
        for name in ["light", "half", "project"]:
            v = d.variants.map(lambda s: s[name]["loss"])
            old = d.variants_ref.map(lambda s: s[name]["loss"])
            print(name, "gain change in native units", interval((old - v) / ref.loss))
        warm = d.index.get_level_values("seed") == 0
        p, q = [s[warm].str[0] for s in (d.warm_seconds, ref.warm_seconds)]
        if p.count() != 64 or q.count() != 64:
            raise ValueError("Missing first warm sample")
        print("first warm", p.quantile(0.95), q.quantile(0.95), p.quantile(0.95) / q.quantile(0.95))


if __name__ == "__main__":
    compare(Path("experiments/runs"))
