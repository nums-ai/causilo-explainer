"""Exploratory stability veto applied before joining the test ledger."""

import json
from pathlib import Path

import numpy as np

from .paired import read, strict_replay
from .report import report


def veto(selected, oof):
    if selected == "native":
        return selected
    a = np.asarray(oof[selected])
    b = np.asarray(oof["native"])
    if a.shape != (3,) or b.shape != (3,) or not np.isfinite([a, b]).all():
        raise ValueError("Incomplete OOF selection")
    return selected if np.all(a < b) else "native"


def compare(root):
    choices = read(root, "strict")
    stable = choices.copy()
    stable["selected"] = [veto(r.selected, r.oof) for r in choices.itertuples()]
    extension = read(root, "expand_regular_retry")
    for name, decisions in (("strict", choices), ("stable", stable)):
        path = root / (name + "_replay.jsonl")
        strict_replay(decisions, extension).to_json(
            path, orient="records", lines=True, double_precision=15
        )
        results = report(path, "regular_policy")
        summary = results["all_corrupted"]
        print(
            json.dumps(
                dict(
                    variant=name,
                    selected=decisions.selected.value_counts().to_dict(),
                    coverage=results["policy_coverage"],
                    metrics={
                        k: v["policy"]
                        for k, v in summary.items()
                        if isinstance(v, dict) and "policy" in v
                    },
                )
            )
        )


if __name__ == "__main__":
    compare(Path("experiments/runs"))
