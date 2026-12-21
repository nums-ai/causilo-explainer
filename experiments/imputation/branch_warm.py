"""Time only the 16 seed-zero cases changed by wide screening and paired differences."""

import hashlib
import json
import signal
import time
from pathlib import Path

import numpy as np

TABLES = ("MIC", "coil2000_insurance_policies", "SDSS17", "kddcup09_appetency")


def main():
    from .common import ROOT, measure, record
    from .differences import eligible, predict
    from .rq2 import SHIFTS, load, loss_metrics, mask
    from .screen_extension import eligible as wide
    from .specialist import predict as native

    tasks = {
        t["dataset_name"]: t
        for t in json.loads((ROOT / "tabarena_manifest.json").read_text())["tasks"]
        if t["eligible"]
    }
    for index, name in enumerate(TABLES):
        t = tasks[name]
        a, b, y, v, split = load(t)
        cache = {}
        metric = t["official_metric"]
        for i, (left, right) in enumerate(SHIFTS[1:5]):
            signal.alarm(290)
            start = time.monotonic()
            x, q = mask(a, a, left, 0), mask(a, b, right, 1000)
            if not (eligible(x, q, metric) or wide(x, q, y, metric)):
                raise ValueError("Outside measured branches")
            meta = dict(
                dataset=name,
                shift=left + "-" + right,
                seed=0,
                split=split,
                mask=hashlib.sha256(x.isna().values.tobytes() + q.isna().values.tobytes()).hexdigest(),
            )
            arms = ("native", "policy")
            for method in arms if (index + i) % 2 else arms[::-1]:

                def score(run):
                    run.cache = cache
                    if time.monotonic() - start > 270:
                        raise TimeoutError("Insufficient time for another repeat")
                    if method == "native":
                        p = native(run, x, q, y, metric, adapt=False)[0]
                        branch = "native"
                    else:
                        p, stats = predict(run, x, q, y, metric, None)
                        branch = stats["path"]
                    return dict(route=branch, **loss_metrics(p, v, y, metric))

                if time.monotonic() - start > 270:
                    record(**meta, method=method, error="budget")
                else:
                    measure(dict(**meta, method=method), score, repeats=20)
            signal.alarm(0)


def compare(root):
    import pandas as pd

    from .differences import combined
    from .fixed_report import KEYS
    from .frozen_peer_report import checked
    from .paired import read
    from .screen_extension import compare as wide

    expected = pd.concat([combined(root), wide(root)])
    expected = expected[expected.index.get_level_values("seed") == 0].sort_index()
    base = read(root, "generalize").query("method=='native'").set_index(KEYS).loc[expected.index]
    data = checked(root, "branch_warm")
    if len(data) != 32 or len(expected) != 16 or not expected.index.is_unique:
        raise ValueError("Incomplete branch timing")
    samples = []
    for method, loss in [("native", base.loss), ("policy", expected.map(lambda v: v["loss"]))]:
        arm = data[data.method.eq(method)].set_index(KEYS).sort_index()
        if not arm.index.equals(expected.index):
            raise ValueError("Unmatched branch timing")
        np.testing.assert_allclose(arm.loss, loss, rtol=1e-5, atol=1e-7, equal_nan=False)
        w = np.stack(arm.warm_seconds)
        if w.shape != (16, 20) or not np.all(np.isfinite(w) & (w > 0)):
            raise ValueError("Invalid samples")
        samples.append(w)
    names = expected.index.get_level_values("dataset")
    for name in (*TABLES, "pooled"):
        z = np.stack(samples)
        a, b = np.quantile(z if name == "pooled" else z[:, names == name], 0.95, axis=(1, 2))
        print(name, a, b, b / a)
    print("peak", data.peak.max(), "max first", data.seconds.max())


if __name__ == "__main__":
    import sys

    if "--compare" in sys.argv:
        compare(Path("experiments/runs"))
    else:
        main()
