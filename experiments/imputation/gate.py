"""Low-cost batch policy. Only missingness frequencies enter the routing rule."""

import hashlib
import json

import numpy as np

from .batch_policy import pilot_mask
from .common import ROOT, measure, record
from .rq2 import PILOT, SHIFTS, evaluate, load, mask
from .supplement import augment


def route(train_mask, query_mask):
    if (
        not train_mask.columns.equals(query_mask.columns)
        or train_mask.empty
        or query_mask.empty
        or any(t != np.dtype(bool) for t in (*train_mask.dtypes, *query_mask.dtypes))
    ):
        raise ValueError("Expected boolean masks with matching columns")
    extra = (query_mask.mean().to_numpy() - train_mask.mean().to_numpy()).clip(min=0)
    return "augmented" if extra.mean() >= 0.15 else "native"


def evaluate_gate(run, x, q, y, v, metric):
    selected = route(x.isna(), q.isna())
    z, u = augment(x, y, q.isna()) if selected == "augmented" else (x, y)
    return dict(selected=selected, **evaluate(run, z, q, u, v, metric, "native", 42))


def main(specialist=False):
    from .specialist import evaluate_specialist

    tasks = {
        t["dataset_name"]: t for t in json.loads((ROOT / "tabarena_manifest.json").read_text())["tasks"]
    }
    cache = {}
    for name in PILOT:
        t = tasks[name]
        try:
            a, b, y, v, sha = load(t)
            for seed in range(3):
                for left, right in SHIFTS:
                    if seed and left == right == "original":
                        continue
                    x = mask(a, a, left, seed)
                    q = pilot_mask(a, b, right, seed + 1000)
                    methods = (
                        ("specialist", "native4", "specialist4") if specialist else ("native", "gate")
                    )
                    for method in methods:

                        def predict(run):
                            run.cache = cache
                            if specialist:
                                return evaluate_specialist(
                                    run,
                                    x,
                                    q,
                                    y,
                                    v,
                                    t["official_metric"],
                                    members=4 if method.endswith("4") else 1,
                                    adapt=method != "native4",
                                )
                            if method == "native":
                                return evaluate(run, x, q, y, v, t["official_metric"], method, seed)
                            return evaluate_gate(run, x, q, y, v, t["official_metric"])

                        measure(
                            dict(
                                dataset=name,
                                shift=left + "-" + right,
                                seed=seed,
                                method=method,
                                split=sha,
                                mask=hashlib.sha256(
                                    x.isna().values.tobytes() + q.isna().values.tobytes()
                                ).hexdigest(),
                            ),
                            predict,
                            repeats=0 if specialist else 20,
                        )
        except Exception as e:
            record(dataset=name, error=str(e)[:240])


if __name__ == "__main__":
    import sys

    main("--specialist" in sys.argv)
