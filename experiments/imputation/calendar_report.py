"""Pair calendar-aware native and record-matching policies on the development panel."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np

from .fixed_report import FIXED, KEYS, audit, verified
from .frozen_peer_report import checked, summarize
from .paired import interval
from .pooled_report import evaluate


def compare(root):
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
    print("original native")
    candidate = panel.copy()
    candidate["peer"] = corrected.peer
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

    (external_check if "--external" in sys.argv else timing if "--warm" in sys.argv else compare)(
        Path("experiments/runs")
    )
