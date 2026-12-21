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


def eligible(x, q, metric):
    from .shortcut import route

    return (
        metric != "rmse"
        and 40000 < len(x) <= 100000
        and len(q) <= 50000
        and x.shape[1] <= 64
        and (x.isna().mean() >= 0.03).mean() >= 0.9
        and (q.isna().mean() >= 0.03).mean() >= 0.9
        and np.maximum((x.isna().mean() - q.isna().mean()).to_numpy(), 0).mean() < 0.05
        and route(x.isna(), q.isna())[0] == "native"
        and enrich(x, q)[0] is not x
    )


def predict(run, x, q, y, metric, pool):
    from .screen_extension import predict as fallback

    if not eligible(x, q, metric):
        return fallback(run, x, q, y, metric, pool)
    variants, d = forecast(run, x, q, y, metric)
    return variants["half"], dict(path="differences", columns=d)


def main(extend=False):
    from itertools import product

    from .common import ROOT, measure, record
    from .rq2 import SHIFTS, load, loss_metrics, mask

    cache = {}
    for t in json.loads((ROOT / "tabarena_manifest.json").read_text())["tasks"]:
        if t["task_id"] not in ((363699,) if extend else ROSTER):
            continue
        a, b, y, v, split = load(t)
        metric = t["official_metric"]
        for seed, (left, right) in product((1, 2) if extend else (0,), SHIFTS[1:5]):
            signal.alarm(290)
            x = mask(a, a, left, seed)
            q = mask(a, b, right, 1000 + seed)
            meta = dict(
                dataset=t["dataset_name"],
                shift=left + "-" + right,
                seed=seed,
                split=split,
                mask=hashlib.sha256(x.isna().values.tobytes() + q.isna().values.tobytes()).hexdigest(),
            )
            if extend and not eligible(x, q, metric):
                raise ValueError("Branch mismatch")
            if enrich(x, q)[0] is x:
                record(**meta, method="preserve", replay="generalize")
            else:

                def score(run):
                    run.cache = cache
                    preds, d = forecast(run, x, q, y, metric)
                    if extend:
                        from .specialist import predict as single

                        second = single(run, x, q, y, metric, adapt=False, seed=137)[0]
                        preds["control"] = (preds["base"] + second) * 0.5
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


def combined(root):
    import pandas as pd

    from .fixed_report import KEYS
    from .frozen_peer_report import checked
    from .paired import read

    first = checked(root, "differences").query("method=='differences'")
    second = checked(root, "differences_extra_retry")
    d = pd.concat([first, second]).set_index(KEYS)
    ref = (
        read(root, "generalize")
        .query(
            "method=='native' and dataset=='SDSS17' and shift in ['mcar10-mcar10','mcar30-mcar30','mar30-mar30','mcar10-mcar50']"
        )
        .set_index(KEYS)
    )
    if (
        len(first) != 4
        or len(second) != 8
        or len(ref) != 12
        or not d.index.is_unique
        or not d.index.sort_values().equals(ref.index.sort_values())
    ):
        raise ValueError("Unexpected large cases")
    base = ref.loss.loc[d.index]
    np.testing.assert_allclose(d.variants.map(lambda v: v["base"]["loss"]), base, rtol=1e-5, atol=1e-7)
    result = d.variants.map(lambda v: v["half"])
    gain = 100 * (1 - result.map(lambda v: v["loss"]) / base)
    extra = second.set_index(KEYS)
    control = extra.variants.map(lambda v: v["control"]["loss"])
    print("half gain by seed", gain.groupby("seed").mean(), "mean", gain.mean())
    print(
        "seeds 1+2",
        gain.loc[extra.index].mean(),
        "control",
        100 * (1 - control / base.loc[extra.index]).mean(),
        "over control",
        100 * (1 - result.loc[extra.index].map(lambda v: v["loss"]) / control).mean(),
        "max seconds",
        extra.seconds.max(),
        "peak",
        extra.peak.max(),
    )
    return result


if __name__ == "__main__":
    if "--compare" in sys.argv:
        compare(Path("experiments/runs"))
    else:
        main("--extend" in sys.argv)
