"""Export matched wide results and combine with the unchanged 32 tasks."""

import json
import sys
from pathlib import Path

import pandas as pd

from .coverage import main
from .paired import KEY, read


def updated(root, guard=False):
    earlier = pd.concat([read(root, t) for t in ("boundedbinary", "boundedmixed")])
    keys = KEY + ["split", "mask", "device"]
    logs = []
    tracks = ["reversebinary", "projectbinary", "boostmixed"]
    if guard:
        tracks.append("guardmixed")
    for t in tracks:
        df = read(root, t)
        walls = pd.DataFrame(
            [
                json.loads(s)
                for s in next(root.glob(t + "-*/output/studio.log")).read_text().splitlines()
                if s.startswith('{"task":') and "wall_seconds" in s
            ]
        ).rename(columns={"pattern": "shift"})
        logs.append(df.merge(walls, on=["shift", "seed"], how="left", validate="one_to_one"))
    new = pd.concat(logs, ignore_index=True)
    if guard:
        corrected = logs[-1]
        assert (
            len(corrected) == 3 and corrected.shared_columns.ge(3).all() and corrected.dense.eq(0).all()
        )
        paired = logs[2].merge(corrected, on=keys, validate="one_to_one", suffixes=("_raw", ""))
        assert len(paired) == 3
        print(
            paired[
                ["seed", "shared_columns", "nrmse_raw", "nrmse", "macro_f1_raw", "macro_f1", "seconds"]
            ]
        )
        keep = logs[2].merge(corrected[keys], on=keys, how="left", indicator=True, validate="one_to_one")
        logs[2] = keep.loc[keep._merge == "left_only"].drop(columns="_merge")
        new = pd.concat(logs, ignore_index=True)
    prior = earlier.query("method=='bounded'")
    pair = new.merge(prior, on=keys, validate="one_to_one", suffixes=("", "_old"))
    assert len(pair) == len(new) == 24 and pair.observed_preserved.all()
    assert (pair.wall_seconds < 290).all()
    cols = [
        "seconds",
        "model_seconds",
        "wall_seconds",
        "peak",
        "nrmse",
        "nrmse_old",
        "macro_f1",
        "macro_f1_old",
    ]
    print(pair.groupby(["dataset", "shift"])[cols].mean().to_string())
    print(pair.groupby("dataset")[cols[:4]].max().to_string())
    print(
        pair.loc[~((pair.seed == 0) & pair["shift"].eq("mcar10"))]
        .groupby("dataset")[cols[4:]]
        .mean()
        .to_string()
    )
    print(
        pair.groupby(["dataset", "tfm_targets", "boosted", "dense", "over_budget"], dropna=False).size()
    )
    pair[
        keys
        + (["shared_columns"] if guard else [])
        + [
            "route",
            "tfm_targets",
            "tfm_queries",
            "trees",
            "boosted",
            "dense",
            "calls",
            "fallback",
            "over_budget",
            "observed_preserved",
            "accuracy",
        ]
        + cols
    ].to_csv(
        Path(__file__).with_name("guarded_results.csv" if guard else "updated_results.csv"),
        index=False,
        float_format="%.8g",
    )
    return pd.concat([new.assign(method="bounded"), earlier.query("method=='median'")])


if __name__ == "__main__":
    root = Path("experiments/runs")
    main(root, wide=updated(root, "--guard" in sys.argv))
