"""Evaluate logarithmic pooling on eligible corrupted classification queries only."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

from .fixed_report import FIXED, KEYS, audit, verified
from .frozen_peer_report import arena, checked, summarize
from .paired import interval, read


def extend_tall(root, scores, expected):
    extension = checked(root, "frozen_tall").set_index(KEYS)
    if not extension.index.sort_values().equals(expected.sort_values()):
        raise ValueError("Different tall extension")
    seed0 = checked(root, "tall_full").query("action == 'native'").set_index(KEYS)
    reused = extension.replay.eq("tall_full")
    if len(seed0) != 20 or not extension[reused].index.sort_values().equals(seed0.index.sort_values()):
        raise ValueError("Wrong pilot replay")
    measured = extension.method.eq("long")
    if not extension.loc[~measured & ~reused, "replay"].eq("projected_mix").all():
        raise ValueError("Missing fallback")
    new = extension[measured]
    changed = pd.concat([new, seed0])
    if not changed.calls.eq(2).all() or not changed.action.eq("native").all():
        raise ValueError("Invalid route")
    baseline = scores.loc[changed.index]
    for k in ("native", "peer"):
        np.testing.assert_allclose(
            changed.variants.map(lambda v: v["base"]["loss"]), baseline[k], rtol=1e-5, atol=1e-7
        )
    for name, d in [("new", new), ("reused", seed0), ("all", changed)]:
        gain = d.variants.map(lambda v: 1 - v["light"]["loss"] / v["base"]["loss"])
        print(
            name,
            len(d),
            interval(gain),
            "harms",
            int((gain < -0.01).sum()),
            "max seconds",
            d.seconds.max(),
            "peak",
            d.peak.max(),
        )
        print(gain.groupby("dataset").mean().round(6).to_dict())
    return changed.variants


def evaluate(root, special=False, tall=False, dropout=False, block=False, matches=False):
    block = block or matches
    if block and dropout:
        raise ValueError("Do not mix query-value adaptation with the mask-only arm")
    tall = tall or dropout or block
    special = special or tall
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
    arms = ("half", "specialized") if special else ("logpool", "batch_logpool")
    if tall:
        for target, k in [("peer", "loss"), ("official_peer", "official")]:
            scores.loc[changes.index, target] = changes.map(lambda v: v["half"][k])
        changes = extend_tall(root, scores, ext.index)
        arms = ("light",)
    if block:
        for target, k in [("peer", "loss"), ("official_peer", "official")]:
            scores.loc[changes.index, target] = changes.map(lambda v: v["light"][k])
        frozen = checked(root, "frozen_block").set_index(KEYS)
        if not frozen.index.sort_values().equals(ext.index.sort_values()):
            raise ValueError("Changed panel")
        active = frozen.method.eq("block")
        if not frozen.loc[~active, "replay"].eq("long_policy").all():
            raise ValueError("Missing replay")
        initial = read(root, "blockpeer_down").dropna(subset=["variants"]).set_index(KEYS)
        if len(initial) != 45:
            raise ValueError("Missing projection pilot")
        both = pd.concat([initial, frozen.loc[active]])
        changes = both.variants
        if not changes.index.is_unique or not both.affected.gt(0).all():
            raise ValueError("Unexpected projected groups")
        for target, k in [("peer", "loss"), ("official_peer", "official")]:
            np.testing.assert_allclose(
                changes.map(lambda v: v["original"][k]),
                scores.loc[changes.index, target],
                rtol=1e-5,
                atol=1e-7,
            )
        print(
            "blocks",
            len(initial),
            active.sum(),
            both.affected.sum(),
            both.calls.max(),
            both.seconds.max(),
            both.peak.max(),
        )
        arms = ("light", "equal")
    if matches:
        for target, k in [("peer", "loss"), ("official_peer", "official")]:
            scores.loc[changes.index, target] = changes.map(lambda v: v["light"][k])
        frozen = checked(root, "frozen_matches").set_index(KEYS)
        if not frozen.index.sort_values().equals(ext.index.sort_values()):
            raise ValueError("Changed extension keys")
        initial = read(root, "matches_down")
        initial["device"] = initial.device.fillna(initial.device.dropna().unique().item())
        initial = initial.set_index(KEYS)
        pilot_keys = scores.index[
            ~scores.index.get_level_values("dataset").isin(ext.index.get_level_values("dataset"))
        ]
        if not initial.index.sort_values().equals(pilot_keys.sort_values()):
            raise ValueError("Changed pilot keys")
        both = pd.concat([initial, frozen])
        active = both.variants.notna()
        if (
            not both.loc[~active, "replay"].eq("projected_peer").all()
            or not both.loc[active, "affected"].gt(0).all()
        ):
            raise ValueError("Incorrect replay")
        changes = both.loc[active, "variants"]
        for target, k in [("peer", "loss"), ("official_peer", "official")]:
            np.testing.assert_allclose(
                changes.map(lambda v: v["original"][k]),
                scores.loc[changes.index, target],
                rtol=1e-5,
                atol=1e-7,
            )
        print("links", both.loc[active].groupby("dataset").affected.agg(["count", "sum"]))
        arms = ("strict",)
    if dropout:
        for target, k in [("peer", "loss"), ("official_peer", "official")]:
            scores.loc[changes.index, target] = changes.map(lambda v: v["light"][k])
        frozen = checked(root, "frozen_dropout").set_index(KEYS)
        if not frozen.index.sort_values().equals(ext.index.sort_values()):
            raise ValueError("Changed panel")
        changed = frozen.method.eq("dropout")
        if (
            not frozen.loc[~changed, "replay"].eq("long_policy").all()
            or not frozen.loc[changed, "slope"].abs().gt(0).all()
        ):
            raise ValueError("Changed decision")
        trial = read(root, "dropout_down").dropna(subset=["variants"]).set_index(KEYS)
        if len(trial) != 48 or not trial.index.is_unique:
            raise ValueError("Incomplete pilot")
        changes = pd.concat([trial[trial.slope.ne(0)].variants, frozen.loc[changed, "variants"]])
        np.testing.assert_allclose(
            changes.map(lambda v: v["base"]["loss"]),
            scores.loc[changes.index, "native"],
            rtol=1e-5,
            atol=1e-7,
        )
        print("batch changes", changes.groupby("shift").size().to_dict())
        print(
            "increment over random",
            interval(changes.map(lambda v: 1 - v["biased"]["loss"] / v["random"]["loss"])),
        )
        arms = ("biased", "random")
    results = {}
    for arm in arms:
        d = scores.copy()
        for target, k in [("peer", "loss"), ("official_peer", "official")]:
            d.loc[changes.index, target] = changes.map(lambda v: v[arm][k])
        results[arm] = d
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
    return results


if __name__ == "__main__":
    import sys

    evaluate(
        Path("experiments/runs"),
        "--special" in sys.argv,
        "--tall" in sys.argv,
        "--dropout" in sys.argv,
        "--block" in sys.argv,
        "--matches" in sys.argv,
    )
