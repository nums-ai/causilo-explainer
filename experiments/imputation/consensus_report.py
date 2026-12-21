"""Pair measured classification changes and unchanged controls by exact masks."""

from pathlib import Path

import numpy as np
import pandas as pd

from .fixed_report import KEYS, audit, verified
from .paired import interval, read


def compare(root, track="consensus_down"):
    scores = read(root, track)
    label = (
        "record_match"
        if track in ("exclude_down", "complement_down", "leaf_down", "kernel_down")
        else "projected_peer"
        if track == "matches_down"
        else "prior_down"
    )
    if track == "kernel_down" and "replay" not in scores:
        scores["replay"] = ""
    reuse = scores.replay.eq(label)
    device = scores.loc[~reuse, "device"].unique().item()
    if device not in next(root.glob(track + "-*/output/studio.log")).read_text().splitlines():
        raise ValueError("Unknown device")
    scores.loc[reuse, "device"] = device
    scores = scores.set_index(KEYS)
    previous = read(root, "prior_down").set_index(KEYS)
    if (
        len(scores) != 192
        or not scores.index.is_unique
        or not scores.index.sort_values().equals(previous.index.sort_values())
    ):
        raise ValueError("Unpaired conditions")
    data = verified(root).set_index(KEYS).loc[scores.index]
    old = previous.variants.reindex(scores.index)
    active = scores.variants.notna()
    if not scores.replay.eq(label).equals(~active):
        raise ValueError("Missing replay")
    print("Measured", active.sum(), "unchanged", (~active).sum())
    actual = scores.variants[active]
    if track in ("matches_down", "exclude_down", "complement_down", "leaf_down", "kernel_down"):
        control = pd.concat(
            [
                read(root, track_name)
                .dropna(subset=["variants"])
                .set_index(KEYS)
                .variants.map(lambda v: v[arm]["loss"])
                for track_name, arm in [("specialized_down", "half"), ("blockpeer_down", "light")]
            ]
        )
        if not control.index.sort_values().equals(scores.index.sort_values()):
            raise ValueError("Incomplete baseline")
        control = control.loc[scores.index]
        if track in ("exclude_down", "complement_down", "leaf_down", "kernel_down"):
            votes = read(root, "matches_down").dropna(subset=["variants"]).set_index(KEYS)
            control.loc[votes.index] = votes.variants.map(lambda v: v["strict"]["loss"])
        print(
            "affected",
            scores.affected.sum(),
            "max first",
            scores.seconds.max(),
            "peak",
            scores.peak.max(),
        )

    np.testing.assert_allclose(
        actual.map(lambda v: v["base" if track in ("em_down", "dropout_down") else "original"]["loss"]),
        data.loc[active, "native"]
        if track in ("em_down", "dropout_down")
        else control[active]
        if track in ("matches_down", "exclude_down", "complement_down", "leaf_down", "kernel_down")
        else read(root, "specialized_down")
        .dropna(subset=["variants"])
        .set_index(KEYS)
        .loc[actual.index, "variants"]
        .map(lambda v: v["half"]["loss"])
        if track == "second_down"
        else old[active].map(lambda v: v["original"]["loss"]),
        rtol=1e-5,
        atol=1e-7,
    )
    if track == "specialized_down":
        control = old.map(lambda v: v["original"]["loss"])
        changed = read(root, "consensus_down").dropna(subset=["variants"]).set_index(KEYS)
        control.loc[changed.index] = changed.variants.map(lambda v: v["logpool"]["loss"])
        np.testing.assert_allclose(
            actual.map(lambda v: v["control"]["loss"]), control[active], rtol=1e-5, atol=1e-7
        )
        first = scores.warm_seconds.str[0].where(active, previous.warm_seconds.str[0])
        native = (
            read(root, "hybrid")
            .query("method=='native'")
            .set_index(KEYS)
            .loc[scores.index]
            .warm_seconds.str[0]
        )
        native = native[native.index.get_level_values("seed") == 0]
        if (
            first.count() != 64
            or native.count() != 64
            or not first.dropna().index.equals(native.dropna().index)
        ):
            raise ValueError("Unmatched warm samples")
        print(
            "first warm p95 screen",
            first.quantile(0.95),
            native.quantile(0.95),
            first.quantile(0.95) / native.quantile(0.95),
        )
        print(
            "affected", scores.affected.sum(), "max calls", scores.calls.max(), "peak", scores.peak.max()
        )
    if track in ("arithmetic_down", "dropout_down"):
        control = old.map(lambda v: v["original"]["loss"])
        original = read(root, "specialized_down").dropna(subset=["variants"]).set_index(KEYS)
        if track == "arithmetic_down" and not original.index.sort_values().equals(
            scores.index[active | scores.unchanged_special.eq(True)].sort_values()
        ):
            raise ValueError("Unexpected comparison")
        control.loc[original.index] = original.variants.map(lambda v: v["half"]["loss"])
        if track == "dropout_down":
            if (
                not scores.index[active]
                .sort_values()
                .equals(original.index[original.action.eq("half")].sort_values())
            ):
                raise ValueError("Unexpected diffuse panel")
            print(scores.slope.dropna().groupby("shift").describe())
            print(
                "vs random",
                interval(actual.map(lambda v: 1 - v["biased"]["loss"] / v["random"]["loss"])),
            )
        else:
            print("expression counts", scores.expressions.value_counts().to_dict())
    if track == "second_down":
        original = read(root, "specialized_down").dropna(subset=["variants"]).set_index(KEYS)
        if not scores.index[active].sort_values().equals(original.index.sort_values()):
            raise ValueError("Unmatched controls")
        control = old.map(lambda v: v["original"]["loss"])
        control.loc[original.index] = original.variants.map(lambda v: v["half"]["loss"])
        print(
            "added",
            scores.added.sum(),
            "calls",
            scores.calls.max(),
            "max contexts",
            scores.contexts.max(),
        )
    if track == "blockpeer_down":
        complement = read(root, "specialized_down").dropna(subset=["variants"]).set_index(KEYS)
        if not complement.index.sort_values().equals(scores.index[~active].sort_values()):
            raise ValueError("Invalid block complement")
        control = old.map(lambda v: v["original"]["loss"])
        control.loc[complement.index] = complement.variants.map(lambda v: v["half"]["loss"])
        print(
            "affected", scores.affected.sum(), "max calls", scores.calls.max(), "peak", scores.peak.max()
        )
    for key in actual.iloc[0]:
        reference = "soft" if key.startswith("batch_") else "original"
        base = old.map(lambda v: v[reference]["loss"])
        if track in (
            "blockpeer_down",
            "arithmetic_down",
            "dropout_down",
            "second_down",
            "matches_down",
            "exclude_down",
            "complement_down",
            "leaf_down",
            "kernel_down",
        ):
            base = control
        loss = base.copy()
        loss.loc[active] = actual.map(lambda v: v[key]["loss"])
        if track == "specialized_down":
            print("increment", interval(1 - loss / control))
        data["router"] = loss
        result = audit(data.reset_index())
        print(
            key,
            result["gain"],
            result["harm1"],
            result["harm5"],
            result["wins"],
            round(result["expanded_regret"]["mean"], 6),
            interval(1 - loss / base),
        )


if __name__ == "__main__":
    import sys

    compare(Path("experiments/runs"), *sys.argv[1:])
