"""Evaluate conditional draws and mask-matched contexts on the original pilot splits."""

import hashlib
import json

import pandas as pd

from .batch_policy import pilot_mask, resample
from .common import ROOT, measure, record
from .rq2 import PILOT, SHIFTS, evaluate, load, mask


def augment(x, y, missing, *, half=False):
    """Append one thinned view per changed row, retaining the original observations."""
    extra = resample(x, missing.to_numpy(), 42, True)
    changed = (extra.isna() & x.notna()).any(axis=1)
    if half:
        import numpy as np

        selected = np.flatnonzero(changed.to_numpy())
        remove = np.random.default_rng(42).choice(selected, size=len(selected) // 2, replace=False)
        changed.iloc[remove] = False
    return (
        pd.concat([x, extra.loc[changed]], ignore_index=True),
        pd.concat([y, y.loc[changed]], ignore_index=True),
    )


def main():
    tasks = {
        t["dataset_name"]: t for t in json.loads((ROOT / "tabarena_manifest.json").read_text())["tasks"]
    }
    cache = {}
    for name in PILOT:
        try:
            t = tasks[name]
            a, b, y, v, sha = load(t)
            for seed in range(3):
                for left, right in SHIFTS:
                    if seed and left == right == "original":
                        continue
                    x = mask(a, a, left, seed)
                    q = pilot_mask(a, b, right, seed + 1000)
                    for method in ("augmented", "multiple"):

                        def predict(run):
                            run.cache = cache
                            z, u = augment(x, y, q.isna()) if method == "augmented" else (x, y)
                            arm = "native" if method == "augmented" else method
                            return dict(
                                context_rows=len(z),
                                **evaluate(run, z, q, u, v, t["official_metric"], arm, seed),
                            )

                        measure(
                            dict(
                                dataset=name,
                                shift=left + "-" + right,
                                seed=seed,
                                method=method,
                                split=sha,
                                train_hash=hashlib.sha256(
                                    pd.util.hash_pandas_object(x).values.tobytes()
                                ).hexdigest(),
                                mask=hashlib.sha256(
                                    x.isna().values.tobytes() + q.isna().values.tobytes()
                                ).hexdigest(),
                            ),
                            predict,
                        )
        except Exception as e:
            record(dataset=name, error=str(e)[:200])


if __name__ == "__main__":
    main()
