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


if __name__ == "__main__":
    compare(Path("experiments/runs"))
