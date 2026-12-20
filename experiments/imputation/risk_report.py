"""Replay exposed external tasks with exact mask, split, seed and device matches."""

from pathlib import Path

import numpy as np

from .fixed_report import KEYS
from .frozen_peer_report import checked, external


def compare(root):
    prior = checked(root, "peer_external").query("panel != 'arena'").copy()
    prior.dataset = prior.dataset.astype(int)
    prior = prior.set_index(KEYS)
    d = checked(root, "risk_external").set_index(KEYS)
    if (
        len(d) != 210
        or not d.index.is_unique
        or not d.index.sort_values().equals(prior.index.sort_values())
    ):
        raise ValueError("Mismatched cases")
    active = d.variants.notna()
    if not d.replay.eq("peer_external").equals(~active) or not active.equals(
        prior.active.reindex(d.index).astype(bool)
    ):
        raise ValueError("Unmatched eligibility")
    results = d.variants[active]
    np.testing.assert_allclose(
        results.map(lambda v: v["original"]["loss"]),
        prior.loc[results.index, "loss"],
        atol=1e-7,
        rtol=1e-5,
    )
    inflation = results.map(lambda v: v["capped"]["loss"] - 1.009 * v["base"]["loss"])
    if inflation.max() > 1e-9:
        raise ValueError("Risk bound exceeded")
    print("active", len(results), "preserved", int((~active).sum()), "worst excess", inflation.max())
    print(d[active].groupby(["panel", "shift"])[["narrow", "stable"]].sum())
    for arm in ["logpool", "batch", "sparse", "familiar", "capped"]:
        revised = prior.copy()
        revised.loc[results.index, "loss"] = results.map(lambda v: v[arm]["loss"])
        print("arm", arm)
        external(root, revised.reset_index())


if __name__ == "__main__":
    compare(Path("experiments/runs"))
