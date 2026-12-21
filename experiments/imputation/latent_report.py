"""Compare latent predictions with verified scores under identical masks."""

from pathlib import Path

import numpy as np
import pandas as pd

from .paired import KEY, interval, read
from .router_report import joined


def compare_compact(root, track, data, keys):
    reference = read(root, "widths_open").set_index(keys)
    if track in ("ordinal_open", "probit_open"):
        reference = read(root, "compact_iqr_open").set_index(keys)
        reused = data.replay.eq("compact_iqr_open")
        if not reused.equals(data.variants.isna()):
            raise ValueError("Missing compact comparison")
        data.loc[reused, "device"] = reference.index.get_level_values("device").unique().item()
    partial = track.removesuffix("_retry") in ("bands_open", "differences_open", "partition_open")
    if partial:
        reused = data.replay.eq("cap64_open")
        if not reused.equals(data.variants.isna()) or reused.all():
            raise ValueError("Incomplete difference replay")
        data.loc[reused, "device"] = reference.index.get_level_values("device").unique().item()
    scores = data.set_index(keys)
    if (
        len(scores) != 90
        or not scores.index.is_unique
        or not reference.index.sort_values().equals(scores.index.sort_values())
    ):
        raise ValueError("Unmatched masks")
    observed = scores.variants.dropna()
    if not partial and track not in ("ordinal_open", "probit_open") and len(observed) != 90:
        raise ValueError("Missing measured outcomes")
    print(
        "Measured",
        len(observed),
        "mean",
        scores.seconds.mean(),
        "max",
        scores.seconds.max(),
        "calls",
        scores.calls.max(),
        "peaks",
        scores.peak.max(),
        scores.peer_peak.max(),
    )
    controls = pd.DataFrame(
        reference.variants.map(lambda v: v["precise"]).to_list(), index=reference.index
    )
    if track.removesuffix("_retry") in (
        "modules_open",
        "differences_open",
        "bands_open",
        "lift_open",
        "partition_open",
        "marginal_open",
        "envelope_open",
        "readout_open",
    ):
        ref = read(root, "cap64_open").set_index(keys).loc[controls.index]
        controls = pd.DataFrame(ref.variants.map(lambda v: v["cap64"]).to_list(), index=ref.index)
    for name in observed.iloc[0]:
        out = controls.copy()
        out.loc[observed.index] = pd.DataFrame(
            observed.map(lambda v: v[name]).to_list(), index=observed.index
        ).astype(controls.dtypes)
        if track == "focused_open":
            full = read(root, "risk_cap_open").set_index(keys).loc[out.index]
            np.testing.assert_allclose(
                out.nrmse, full.variants.map(lambda v: v["cap64"]["nrmse"]), atol=1e-7, rtol=1e-5
            )
        if track == "cap64_open":
            full = read(root, "risk_cap_open").set_index(keys).loc[out.index]
            target = pd.DataFrame(full.variants.map(lambda v: v["cap64"]).to_list(), index=out.index)
            np.testing.assert_allclose(out, target, atol=1e-10, rtol=1e-9)
        if name in ("original", "precise", "control"):
            np.testing.assert_allclose(out, controls, atol=1e-7, rtol=1e-5)
        print(name, out.groupby("shift")[["nrmse", "accuracy"]].mean())
        for metric in ("nrmse", "accuracy"):
            print(metric, interval((out[metric] - controls[metric]).dropna()))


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
        if prefix in (
            "compact_iqr",
            "duel",
            "ordinal",
            "lean",
            "kernel",
            "normalized",
            "risk_cap",
            "cap64",
            "modules",
            "differences",
            "bands",
            "lift",
            "partition",
            "envelope",
            "marginal",
            "readout",
            "focused",
            "probit",
        ):
            return compare_compact(root, open_track, d, keys)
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
        "selection",
        "matches",
        "second",
        "exclude",
        "complement",
        "leaf",
        "kernel",
        "probit",
        "scale",
        "marginal",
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
