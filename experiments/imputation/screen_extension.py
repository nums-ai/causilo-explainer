"""Test the fixed 25% blend on the remaining wide mixed classification masks."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def eligible(x, q, y, metric):
    from .shortcut import route

    if metric == "rmse" or not 64 < x.shape[1] <= 4096 or len(x) > 40000 or len(q) > 20480:
        return False
    change = q.isna().mean().to_numpy() - x.isna().mean().to_numpy()

    return (
        2 <= y.nunique() <= 10
        and (x.isna().mean() >= 0.03).mean() >= 0.9
        and (q.isna().mean() >= 0.03).mean() >= 0.9
        and np.maximum(-change, 0).mean() < 0.05
        and route(x.isna(), q.isna())[0] == "native"
        and (x.nunique() > 2).sum() >= 8
    )


def predict(run, x, q, y, metric, pool):
    """Exploratory wrapper. The panel report combines verified branch outputs."""
    from .screen_wide import peer
    from .specialist import predict as single
    from .support_guard import predict as fallback
    from .wide_peer import fuse

    if not eligible(x, q, y, metric):
        return fallback(run, x, q, y, metric, pool)
    base = single(run, x, q, y, metric, adapt=False)[0]
    extra = peer(run, x, q, y, metric)
    return fuse(base, extra, 0.25), dict(path="wide", columns=48)


def main():
    from .common import ROOT, record
    from .wide_peer import case

    # Only the evaluation harness knows the roster and replayed seed.
    roster = {363624: (0, 1, 2), 363683: (1, 2), 363711: (0, 1, 2)}
    tasks = {t["task_id"]: t for t in json.loads((ROOT / "tabarena_manifest.json").read_text())["tasks"]}
    if len(sys.argv) > 1:
        task, seed = map(int, sys.argv[1:])
        if seed not in roster[task]:
            raise ValueError("Unknown trial")
        case(tasks[task], True, seed=seed, extend=True)
        return
    for task, seeds in roster.items():
        for seed in seeds:
            try:
                subprocess.run(
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "experiments.imputation.screen_extension",
                        str(task),
                        str(seed),
                    ],
                    timeout=290,
                    check=True,
                )
            except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as e:
                record(dataset=tasks[task]["dataset_name"], seed=seed, error=type(e).__name__)


def compare(root):
    from .fixed_report import KEYS
    from .frozen_peer_report import checked
    from .paired import interval, read

    previous = checked(root, "screen_wide").query("dataset=='kddcup09_appetency'")
    new = checked(root, "screen_extension")
    data = pd.concat([previous, new]).set_index(KEYS)
    expected = (
        read(root, "generalize")
        .query(
            "method=='native' and dataset in ['kddcup09_appetency','MIC','coil2000_insurance_policies'] and shift in ['mcar10-mcar10','mcar30-mcar30','mar30-mar30','mcar10-mcar50']"
        )
        .set_index(KEYS)
    )
    if (
        len(new) != 32
        or len(data) != 36
        or not data.index.is_unique
        or not data.index.sort_values().equals(expected.index.sort_values())
    ):
        raise ValueError("Unmatched wide controls")
    base = expected.loss.loc[data.index]
    np.testing.assert_allclose(
        data.variants.map(lambda v: v["native"]["loss"]), base, rtol=1e-5, atol=1e-7
    )
    delta = 1 - data.variants.map(lambda v: v["light"]["loss"]) / base
    print("max first", new.seconds.max(), "peak", new.peak.max(), "max extra", new.extra_seconds.max())
    print("new", interval(delta.loc[new.set_index(KEYS).index]))
    print("combined", interval(delta), "harms", int((delta < -0.01).sum()), int((delta < -0.05).sum()))
    print(delta.groupby(["dataset", "seed"]).mean().unstack())
    print(delta.groupby(["dataset", "shift"]).mean().unstack())
    return data.variants.map(lambda v: v["light"])


if __name__ == "__main__":
    if "--compare" in sys.argv:
        compare(Path("experiments/runs"))
    else:
        main()
