"""Compare one fixed-seed Causilo context with and without correlated differences."""

import hashlib
import json
import signal
import sys
from pathlib import Path

import numpy as np

from .large_boost import enrich

ROSTER = (363628, 363630, 363699)


def forecast(run, a, b, y, metric):
    from .specialist import predict

    x, q = enrich(a, b)
    if x is a:
        raise ValueError("No selected contrasts")
    base = predict(run, a, b, y, metric, adapt=False)[0]
    alt = predict(run, x, q, y, metric, adapt=False)[0]
    return dict(base=base, light=0.75 * base + 0.25 * alt, half=0.5 * (base + alt), direct=alt), x.shape[
        1
    ] - a.shape[1]


def main():
    from .common import ROOT, measure, record
    from .rq2 import SHIFTS, load, loss_metrics, mask

    cache = {}
    for t in json.loads((ROOT / "tabarena_manifest.json").read_text())["tasks"]:
        if t["task_id"] not in ROSTER:
            continue
        a, b, y, v, split = load(t)
        metric = t["official_metric"]
        for left, right in SHIFTS[1:5]:
            signal.alarm(290)
            x = mask(a, a, left, 0)
            q = mask(a, b, right, 1000)
            meta = dict(
                dataset=t["dataset_name"],
                shift=left + "-" + right,
                seed=0,
                split=split,
                mask=hashlib.sha256(x.isna().values.tobytes() + q.isna().values.tobytes()).hexdigest(),
            )
            if enrich(x, q)[0] is x:
                record(**meta, method="preserve", replay="generalize")
            else:

                def score(run):
                    run.cache = cache
                    preds, d = forecast(run, x, q, y, metric)
                    return dict(
                        extra_columns=d,
                        variants={k: loss_metrics(p, v, y, metric) for k, p in preds.items()},
                    )

                measure(
                    dict(**meta, method="differences"), score, repeats=int(left == right == "mcar10")
                )
            signal.alarm(0)


def compare(root):
    from .fixed_report import KEYS
    from .frozen_peer_report import checked
    from .paired import read

    data = checked(root, "differences").set_index(KEYS)
    ref = (
        read(root, "generalize")
        .query(
            "method=='native' and seed==0 and dataset in ['SDSS17','customer_satisfaction_in_airline','Diabetes130US'] and shift in ['mcar10-mcar10','mcar30-mcar30','mar30-mar30','mcar10-mcar50']"
        )
        .set_index(KEYS)
    )
    if (
        len(data) != 12
        or not data.index.is_unique
        or not data.index.sort_values().equals(ref.index.sort_values())
    ):
        raise ValueError("Mismatched pilot control")
    active = data.method.eq("differences")
    if (
        not active.equals(data.variants.notna())
        or not data.loc[~active, "replay"].eq("generalize").all()
    ):
        raise ValueError("Invalid measurement or replay")
    d = data.loc[active].copy()
    base = ref.loss.loc[d.index]
    np.testing.assert_allclose(d.variants.map(lambda v: v["base"]["loss"]), base, rtol=1e-5, atol=1e-7)
    for arm in ("light", "half", "direct"):
        d[arm] = 100 * (1 - d.variants.map(lambda v: v[arm]["loss"]) / base)
    print(
        d.reset_index()[
            ["dataset", "shift", "extra_columns", "seconds", "light", "half", "direct"]
        ].to_string(index=False)
    )
    print(
        "means",
        d[["light", "half", "direct"]].mean(),
        "peak",
        d.peak.max(),
        "warm",
        d.warm_seconds.dropna().to_list(),
    )


if __name__ == "__main__":
    if "--compare" in sys.argv:
        compare(Path("experiments/runs"))
    else:
        main()
