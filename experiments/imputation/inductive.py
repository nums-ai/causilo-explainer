"""Reconstruction on artificially hidden test cells in official splits."""

import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from .common import ROOT, measure, record
from .rq2 import load, mask


def score(run, x, q, truth, method):
    _, pred = run.complete(x, q, method)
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


def main():
    for t in json.loads((ROOT / "tabarena_manifest.json").read_text())["tasks"]:
        if not t["eligible"]:
            continue
        name = t["dataset_name"]
        try:
            a, b, _, _, sha = load(t)
            for pattern in ("mcar10", "mcar30", "mar30", "block30"):
                for seed in range(3):
                    x = mask(a, a, pattern, seed)
                    q = mask(a, b, pattern, seed + 1000)
                    for method in ("median", "pr12"):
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
                        measure(meta, lambda r: score(r, x, q, b, method))
        except Exception as e:
            record(dataset=name, error=str(e)[:200])


if __name__ == "__main__":
    main()
