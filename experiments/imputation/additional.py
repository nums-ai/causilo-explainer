"""Evaluate the two mask samplers on the disjoint pilot extension."""

import hashlib
import json

from .batch_policy import choose
from .common import ROOT, measure, record
from .expand import conditions
from .rq2 import PILOT, load, mask


def main():
    cache = {}
    for task in json.loads((ROOT / "tabarena_manifest.json").read_text())["tasks"]:
        name = task["dataset_name"]
        if name not in PILOT:
            continue
        try:
            a, b, y, _, sha = load(task)
            for seed, left, right in conditions("pilot", a.shape[1]):
                x = mask(a, a, left, seed)
                missing = mask(a, b, right, seed + 1000).isna().reset_index(drop=True)
                for method in ("batch_raw", "batch_thin"):

                    def fit(run):
                        run.cache = cache
                        return choose(
                            run, x, y, missing, task["official_metric"], calibrate=method == "batch_thin"
                        )[1]

                    measure(
                        dict(
                            dataset=name,
                            shift=left + "-" + right,
                            seed=seed,
                            method=method,
                            split=sha,
                            mask=hashlib.sha256(
                                x.isna().values.tobytes() + missing.values.tobytes()
                            ).hexdigest(),
                        ),
                        fit,
                    )
        except Exception as e:
            record(dataset=name, error=str(e)[:200])


if __name__ == "__main__":
    main()
