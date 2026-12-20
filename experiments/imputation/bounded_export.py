"""Regenerate the 24-record audit table from the two frozen logs."""

import json
from pathlib import Path

import pandas as pd

from .paired import read


def main():
    r = Path("experiments/runs")
    logs = []
    for track, job in [("boundedbinary", 14739), ("boundedmixed", 14743)]:
        d = read(r, track)
        walls = pd.DataFrame(
            [
                json.loads(line)
                for line in next(r.glob(track + "-*/output/studio.log")).read_text().splitlines()
                if line.startswith('{"task":') and "wall_seconds" in line
            ]
        ).rename(columns={"pattern": "shift"})
        key = ["dataset", "shift", "seed", "mask", "split", "device"]
        a = (
            d[d.method == "bounded"]
            .merge(
                d[d.method == "median"][key + ["nrmse", "macro_f1", "accuracy", "seconds"]],
                on=key,
                validate="one_to_one",
                suffixes=("", "_median"),
            )
            .merge(walls, on=["shift", "seed"], validate="one_to_one")
        )
        assert len(a) == 12 and a.observed_preserved.all() and a.wall_seconds.max() < 290
        a["job"] = job
        logs.append(a)
    p = pd.concat(logs)
    refs = pd.read_json(next(r.glob("inductive_wide-*/partial.jsonl")), lines=True)
    matched = refs.merge(p, on=key, validate="many_to_one")
    assert len(matched) == 5
    print(matched[["dataset", "method_x", "seconds_x", "seconds_y"]])
    p[
        [
            "job",
            "dataset",
            "shift",
            "seed",
            "route",
            "tfm_targets",
            "tfm_queries",
            "calls",
            "trees",
            "fallback",
            "model_seconds",
            "seconds",
            "seconds_median",
            "wall_seconds",
            "peak",
            "observed_preserved",
            "nrmse",
            "nrmse_median",
            "macro_f1",
            "macro_f1_median",
            "accuracy",
            "accuracy_median",
            "split",
            "mask",
        ]
    ].to_csv("experiments/imputation/bounded_results.csv", index=False, float_format="%.8g")


if __name__ == "__main__":
    main()
