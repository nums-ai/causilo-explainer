"""Pair calendar-aware native and record-matching policies on the development panel."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np

from .fixed_report import FIXED, KEYS, audit, verified
from .frozen_peer_report import checked, summarize
from .paired import interval
from .pooled_report import evaluate


def apply_selection(root, corrected):
    import pandas as pd

    from .paired import read

    pilot = read(root, "selection_down")
    other = checked(root, "selection_extra")
    if len(pilot) != 192 or len(other) != 624 or set(pilot.dataset) & set(other.dataset):
        raise ValueError("Overlapping or incomplete batch trials")
    trials = []
    for table, marker in [(pilot, "record_match"), (other, "differences")]:
        if ("error" in table and table.error.notna().any()) or not table.replay.eq(marker).equals(
            table.variants.isna()
        ):
            raise ValueError("Unexpected replay")
        device = table.device.dropna().unique().item()
        table["device"] = table.device.fillna(device)
        if (
            device
            not in next(
                root.glob(
                    ("selection_down" if table is pilot else "selection_extra") + "-*/output/studio.log"
                )
            )
            .read_text()
            .splitlines()
        ):
            raise ValueError("Unknown device")
        trials.append(table.set_index(KEYS))
    data = pd.concat(trials)
    if not data.index.is_unique or not data.index.sort_values().equals(corrected.index.sort_values()):
        raise ValueError("Unmatched selection coverage")
    rows = data.dropna(subset=["variants"])
    np.testing.assert_allclose(
        rows.variants.map(lambda v: v["original"]["loss"]),
        corrected.loc[rows.index, "peer"],
        rtol=1e-5,
        atol=1e-7,
    )
    previous = corrected.peer.copy()
    active = rows.loc[rows.slope.ne(0)]
    for col, metric in [("peer", "loss"), ("official_peer", "official")]:
        corrected.loc[active.index, col] = active.variants.map(lambda v: v["half"][metric])
    increment = 1 - corrected.peer / previous
    print("transductive only", len(rows), "measured", len(active), "nonzero", interval(increment))
    print(
        "additional cases",
        interval(increment.loc[trials[1].index]),
        "max seconds",
        other.seconds.max(),
        "peak",
        other.peak.max(),
        "worker",
        other.peer_peak.max(),
    )
    print("active", increment.loc[active.index].groupby("shift").agg(["size", "mean", "min", "max"]))


def compare(root, *, routes=False, screen=False, differences=False, selection=False):
    differences = differences or selection
    with redirect_stdout(StringIO()):
        panel = evaluate(root, matches=True)["strict"]
        fixed = verified(root).set_index(KEYS).dropna(subset=FIXED)
    trials = checked(root, "calendar_peer").set_index(KEYS)
    expected = panel.index[panel.metric.ne("rmse")]
    if not trials.index.is_unique or not trials.index.sort_values().equals(expected.sort_values()):
        raise ValueError("Unexpected classification masks")
    active = trials.method.eq("calendar_peer")
    if (
        not trials.variants.notna().equals(active)
        or not trials.loc[~active, "replay"].eq("record_match").all()
    ):
        raise ValueError("Missing replay")
    changes = trials.loc[active]
    print(
        "measured",
        len(changes),
        "unchanged classifications",
        len(trials) - len(changes),
        "max seconds",
        changes.seconds.max(),
        "peaks",
        changes.peak.max(),
        changes.peer_peak.max(),
    )
    print(changes.groupby("dataset").size())
    for key, source in [("peer", "original"), ("native", "native")]:
        np.testing.assert_allclose(
            panel.loc[changes.index, key],
            changes.variants.map(lambda v: v[source]["loss"]),
            atol=1e-7,
            rtol=1e-5,
        )
    corrected = panel.copy()
    for key, source in [("peer", "calendar"), ("native", "native_calendar")]:
        corrected.loc[changes.index, key] = changes.variants.map(lambda v: v[source]["loss"])
        corrected.loc[changes.index, "official_" + key] = changes.variants.map(
            lambda v: v[source]["official"]
        )
        print(source, interval(1 - corrected[key] / panel[key]))
    print(
        "changed cases",
        corrected.loc[changes.index]
        .groupby("dataset")[["native", "peer", "official_native", "official_peer"]]
        .mean(),
    )
    if screen or differences:
        from .screen_extension import compare as evaluate_wide

        scores = evaluate_wide(root)
        np.testing.assert_allclose(
            corrected.loc[scores.index, "peer"],
            corrected.loc[scores.index, "native"],
            rtol=1e-5,
            atol=1e-7,
        )
        previous = corrected.peer.copy()
        corrected.loc[scores.index, "peer"] = scores.map(lambda v: v["loss"])
        corrected.loc[scores.index, "official_peer"] = scores.map(lambda v: v["official"])
        print("wide increment", interval(1 - corrected.peer / previous))
    if differences:
        from .differences import combined

        scores = combined(root)
        np.testing.assert_allclose(
            corrected.loc[scores.index, "peer"],
            corrected.loc[scores.index, "native"],
            rtol=1e-5,
            atol=1e-7,
        )
        previous = corrected.peer.copy()
        corrected.loc[scores.index, "peer"] = scores.map(lambda v: v["loss"])
        corrected.loc[scores.index, "official_peer"] = scores.map(lambda v: v["official"])
        print("differences increment", interval(1 - corrected.peer / previous))
    if selection:
        apply_selection(root, corrected)
    print("original native")
    candidate = panel.copy()
    candidate["peer"] = corrected.peer
    candidate["official_peer"] = corrected.official_peer
    if routes:
        from .record_match import audit_routes

        paths = audit_routes()
        d = candidate.reset_index()
        d["branch"] = [paths[(r.dataset, r.shift, r.seed)] for r in d.itertuples()]
        d["gain"] = 100 * (1 - d.peer / d.native)
        d["harm"] = d.gain < -1
        if len(paths) != len(d) or len(d) != 816:
            raise ValueError("Incomplete downstream branch replay")
        print(d.groupby("branch").agg({"gain": ["mean", "size"], "harm": "sum"}))
        print(d.pivot_table(values="gain", index="shift", columns="branch"))
    summarize(candidate)
    print("matched encoding")
    summarize(corrected)
    fixed["router"] = corrected.peer
    print("original fixed", audit(fixed.reset_index()))
    fixed["native"] = corrected.native
    print("normalized native in fixed set", audit(fixed.reset_index()))


def timing(root):
    trials = checked(root, "calendar_peer")
    expected = trials.loc[trials.method.eq("calendar_peer") & trials.seed.eq(0)].set_index(KEYS)
    times = checked(root, "calendar_warm")
    if len(expected) != 8 or len(times) != 24:
        raise ValueError("Unexpected time panel")
    latency = {}
    for arm in ("native", "native_calendar", "calendar"):
        rows = times.loc[times.method.eq(arm)].set_index(KEYS)
        if not rows.index.sort_values().equals(expected.index.sort_values()):
            raise ValueError("Unmatched time trials")
        rows = rows.loc[expected.index]
        np.testing.assert_allclose(
            rows.loss, expected.variants.map(lambda v: v[arm]["loss"]), rtol=1e-5, atol=1e-7
        )
        warm = np.array(rows.warm_seconds.to_list())
        if warm.shape != (8, 20) or not np.isfinite(warm).all() or (warm <= 0).any():
            raise ValueError("Incomplete repeats")
        latency[arm] = np.quantile(warm, 0.95)
        print(
            arm,
            latency[arm],
            "first max",
            rows.seconds.max(),
            "calls",
            rows.calls.max(),
            "peak",
            rows.peak.max(),
        )
    print(
        "vs native",
        latency["calendar"] / latency["native"],
        "vs converted",
        latency["calendar"] / latency["native_calendar"],
    )


def external_check(root):
    from .frozen_peer_report import external

    prior = checked(root, "peer_external").query("panel!='arena'").copy()
    prior.dataset = prior.dataset.astype(int)
    prior = prior.set_index(KEYS)
    out = checked(root, "calendar_external").set_index(KEYS)
    if (
        len(out) != 210
        or not out.index.is_unique
        or not out.index.sort_values().equals(prior.index.sort_values())
    ):
        raise ValueError("Missing or mismatched external cases")
    keep = out.method.eq("preserve")
    if keep.any():
        if (
            not out.loc[keep, "replay"].eq("peer_external").all()
            or prior.loc[out.index[keep], "active"].any()
        ):
            raise ValueError("Wrong preserved branch")
        out.loc[keep, "loss"] = prior.loss.reindex(out.index[keep])
    if not out.loss.gt(0).all() or not out.panel.equals(prior.panel.reindex(out.index)):
        raise ValueError("Invalid results")
    print(
        "changed",
        int((~keep).sum()),
        "reused",
        keep.sum(),
        "max seconds",
        out.seconds.max(),
        "peak",
        out.peak.max(),
    )
    external(root, out.reset_index())


if __name__ == "__main__":
    import sys

    root = Path("experiments/runs")
    if "--external" in sys.argv:
        external_check(root)
    elif "--warm" in sys.argv:
        timing(root)
    else:
        compare(
            root,
            routes="--routes" in sys.argv,
            screen="--screen" in sys.argv,
            differences="--differences" in sys.argv,
            selection="--selection" in sys.argv,
        )
