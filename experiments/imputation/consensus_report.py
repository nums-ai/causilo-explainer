"""Pair measured classification changes and unchanged controls by exact masks."""

from pathlib import Path

import numpy as np

from .fixed_report import KEYS, audit, verified
from .paired import interval, read


def compare(root, track="consensus_down"):
    scores = read(root, track)
    reuse = scores.replay.eq("prior_down")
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
    if not scores.replay.eq("prior_down").equals(~active):
        raise ValueError("Missing replay")
    print("Measured", active.sum(), "unchanged", (~active).sum())
    actual = scores.variants[active]
    np.testing.assert_allclose(
        actual.map(lambda v: v["base" if track == "em_down" else "original"]["loss"]),
        data.loc[active, "native"]
        if track == "em_down"
        else old[active].map(lambda v: v["original"]["loss"]),
        rtol=1e-5,
        atol=1e-7,
    )
    for key in actual.iloc[0]:
        reference = "soft" if key.startswith("batch_") else "original"
        base = old.map(lambda v: v[reference]["loss"])
        loss = base.copy()
        loss.loc[active] = actual.map(lambda v: v[key]["loss"])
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
