"""Fit policies once per distinct observed training set. Emit no test predictions."""

import hashlib
import json

import pandas as pd

from .common import ROOT, measure, record
from .rq2 import PILOT, deployment_choice, load, mask


def main():
    tasks = {
        t["dataset_name"]: t for t in json.loads((ROOT / "tabarena_manifest.json").read_text())["tasks"]
    }
    cache = {}
    for name in PILOT:
        try:
            t = tasks[name]
            a, _, y, _, sha = load(t)
            for seed in range(3):
                for pattern in ("original", "mcar10", "mcar30", "mar30"):
                    if seed and pattern == "original":
                        continue
                    x = mask(a, a, pattern, seed)

                    def fit(run):
                        run.cache = cache
                        return deployment_choice(run, x, y, t["official_metric"])[1]

                    measure(
                        dict(
                            dataset=name,
                            split=sha,
                            seed=seed,
                            train=pattern,
                            train_hash=hashlib.sha256(
                                pd.util.hash_pandas_object(x).values.tobytes()
                            ).hexdigest(),
                        ),
                        fit,
                    )
        except Exception as e:
            record(dataset=name, error=str(e)[:240])


if __name__ == "__main__":
    main()
