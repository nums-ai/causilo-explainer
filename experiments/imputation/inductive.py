"""Reconstruction on artificially hidden test cells in official splits."""

import argparse
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from .adapter import ColumnBatch
from .common import ROOT, measure, record
from .rq2 import PILOT, load, mask


def score(run, x, q, truth, method, model):
    if method == "observed":
        cats = [j for j, c in enumerate(x) if not pd.api.types.is_numeric_dtype(x[c])]
        pred = model.predict(run, x, cats, 1, query_frame=q)
        if pred.isna().any().any():
            raise ValueError("Incomplete reconstruction")
        for c in q:
            ix = q[c].notna()
            np.testing.assert_array_equal(q.loc[ix, c].to_numpy(), pred.loc[ix, c].to_numpy())
    else:
        _, pred = run.complete(x, q, "reuse" if method == "pr12" else method)
    return reconstruction(x, q, truth, pred)


def reconstruction(x, q, truth, pred):
    errors, accuracy, f1 = [], [], []
    for c in q:
        hidden = q[c].isna() & truth[c].notna()
        if not hidden.any():
            continue
        actual = truth.loc[hidden, c]
        est = pred.loc[hidden, c]
        if pd.api.types.is_numeric_dtype(x[c]):
            scale = x[c].std(ddof=0)
            if scale > 0:
                errors.append(np.sqrt(np.mean((est - actual) ** 2)) / scale)
        else:
            accuracy.append(np.mean(est.astype(object).to_numpy() == actual.to_numpy()))
            f1.append(f1_score(actual.astype(str), est.astype(str), average="macro", zero_division=0))
    return dict(
        nrmse=float(np.mean(errors)) if errors else None,
        accuracy=float(np.mean(accuracy)) if accuracy else None,
        macro_f1=float(np.mean(f1)) if f1 else None,
        n_numeric=len(errors),
        n_categorical=len(accuracy),
    )


def shard(name):
    if name in PILOT:
        return "pilot"
    if name in ("hiva_agnostic", "kddcup09_appetency"):
        return "wide"
    if name in (
        "bank-marketing",
        "Amazon_employee_access",
        "customer_satisfaction_in_airline",
        "Diabetes130US",
        "diamonds",
        "Food_Delivery_Time",
        "SDSS17",
    ):
        return "large"
    return "regular"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--shard", choices=["regular", "large", "wide"])
    parser.add_argument("--phase", choices=["first", "other"])
    args = parser.parse_args()
    weights = {}
    model = ColumnBatch()
    for t in json.loads((ROOT / "tabarena_manifest.json").read_text())["tasks"]:
        if not t["eligible"]:
            continue
        name = t["dataset_name"]
        if (name in PILOT) != args.pilot or (args.shard and shard(name) != args.shard):
            continue
        try:
            a, b, _, _, sha = load(t)
            for pattern in ("mcar10", "mcar30", "mar30", "block30"):
                for seed in range(3):
                    if args.phase and (args.phase == "first") != (pattern == "mcar10" and seed == 0):
                        continue
                    x = mask(a, a, pattern, seed)
                    q = mask(a, b, pattern, seed + 1000)
                    for method in ("median", "observed", "pr12"):
                        meta = dict(
                            dataset=name,
                            shift=pattern,
                            seed=seed,
                            method=method,
                            split=sha,
                            mask=hashlib.sha256(
                                x.isna().values.tobytes() + q.isna().values.tobytes()
                            ).hexdigest(),
                        )

                        def evaluate(run):
                            run.cache = weights
                            return score(run, x, q, b, method, model)

                        measure(meta, evaluate)
        except Exception as e:
            record(dataset=name, error=str(e)[:200])


if __name__ == "__main__":
    main()
