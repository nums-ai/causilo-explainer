"""Evaluate logarithmic pooling on eligible corrupted classification queries only."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

from .fixed_report import FIXED, KEYS, audit, verified
from .frozen_peer_report import arena, checked, summarize
from .paired import interval, read


def evaluate(root, special=False):
    raw = checked(root, "peer_external")
    with redirect_stdout(StringIO()):
        scores = arena(root, raw.query("panel=='arena'"))
        fixed = verified(root).set_index(KEYS).dropna(subset=FIXED)
    scores = scores[scores.index.get_level_values("shift") != "original-original"].copy()
    pilot = read(root, "consensus_down").dropna(subset=["variants"]).set_index(KEYS)
    ext = checked(root, "frozen_consensus").set_index(KEYS)
    previous = checked(root, "frozen_peer").set_index(KEYS).loc[ext.index]
    if len(ext) != 650 or not ext.index.is_unique or len(pilot) != 74:
        raise ValueError("Wrong panel")
    active = ext.method.eq("consensus")
    eligible = (
        previous.method.eq("peer")
        & (previous.index.get_level_values("shift") != "original-original")
        & previous.metric.ne("rmse")
    )
    if not active.equals(eligible) or not ext.loc[~active, "replay"].eq("frozen_peer").all():
        raise ValueError("Invalid route")
    changes = pd.concat([pilot.variants, ext.loc[active, "variants"]])
    if not changes.index.is_unique or not scores.loc[changes.index, "metric"].ne("rmse").all():
        raise ValueError("Overlapping or invalid conditions")
    np.testing.assert_allclose(
        changes.map(lambda v: v["original"]["loss"]),
        scores.loc[changes.index, "peer"],
        rtol=1e-5,
        atol=1e-7,
    )
    print("pilot, extension, total", len(pilot), int(active.sum()), len(scores))
    outside = scores.index.get_level_values("dataset").isin(ext.index.get_level_values("dataset"))
    if special:
        # Restore the frozen logarithmic control before comparing the new forecasts.
        for target, k in [("peer", "loss"), ("official_peer", "official")]:
            scores.loc[changes.index, target] = changes.map(lambda v: v["logpool"][k])
        further = checked(root, "frozen_special").set_index(KEYS)
        if not further.index.is_unique or not further.index.sort_values().equals(
            ext.index.sort_values()
        ):
            raise ValueError("Extension mismatch")
        further = further.loc[ext.index]
        if (
            not active.equals(further.method.eq("special"))
            or not further.loc[~active, "replay"].eq("frozen_peer").all()
        ):
            raise ValueError("Specialization route mismatch")
        initial = read(root, "specialized_down").dropna(subset=["variants"]).set_index(KEYS)
        changes = pd.concat([initial.variants, further.loc[active, "variants"]])
        if len(initial) != 147 or not changes.index.is_unique:
            raise ValueError("Pilot mismatch")
        np.testing.assert_allclose(
            changes.map(lambda v: v["control"]["loss"]),
            scores.loc[changes.index, "peer"],
            rtol=1e-5,
            atol=1e-7,
        )
        print("specialized", len(initial), active.sum())
    for arm in ("half", "specialized") if special else ("logpool", "batch_logpool"):
        d = scores.copy()
        for target, k in [("peer", "loss"), ("official_peer", "official")]:
            d.loc[changes.index, target] = changes.map(lambda v: v[arm][k])
        print(arm)
        for label, selector in [("8", ~outside), ("26", outside), ("34", np.ones(len(d), bool))]:
            print(label)
            summarize(d[selector])
            print(
                "gain vs previous", interval(1 - d.loc[selector, "peer"] / scores.loc[selector, "peer"])
            )
        fixed["router"] = d.peer
        print("fixed subset", audit(fixed.reset_index()))
        print(d.groupby("metric")[["official_native", "official_peer"]].mean())


if __name__ == "__main__":
    import sys

    evaluate(Path("experiments/runs"), "--special" in sys.argv)
