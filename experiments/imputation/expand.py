"""Disjoint extension of the pilot using corrected block widths and actual draws."""

import argparse
import hashlib
import json

import pandas as pd

from .common import ROOT, measure, record
from .inductive import shard
from .rq2 import EXTRA, SHIFTS, evaluate, load, mask
from .supplement import augment


def conditions(group, width):
    for seed in range(3):
        for left, right in SHIFTS + EXTRA:
            if seed and left == right == "original":
                continue
            changed = right == "block30" and width % 2 == 1
            if group == "pilot" and (left, right) in SHIFTS and not changed:
                continue
            yield seed, left, right


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("group", choices=("pilot", "regular", "large", "wide"))
    parser.add_argument("--partition", choices=["single", "remaining"])
    args = parser.parse_args()
    group = args.group
    cache = {}
    for t in json.loads((ROOT / "tabarena_manifest.json").read_text())["tasks"]:
        name = t["dataset_name"]
        if not t["eligible"] or shard(name) != group:
            continue
        if args.partition and (args.partition == "single") != (t["task_id"] == 363613):
            continue
        try:
            a, b, y, v, sha = load(t)
        except Exception as e:
            record(dataset=name, error=str(e)[:200])
            continue

        def fit_key(condition):
            seed, left, _ = condition
            return left, 0 if left == "original" else seed

        previous = None
        for seed, left, right in sorted(conditions(group, a.shape[1]), key=fit_key):
            current = fit_key((seed, left, right))
            if current != previous:
                states = {}
                previous = current
            try:
                x = mask(a, a, left, seed)
                q = mask(a, b, right, 1000 + seed)
                meta = dict(
                    dataset=name,
                    shift=left + "-" + right,
                    seed=seed,
                    split=sha,
                    train_hash=hashlib.sha256(
                        pd.util.hash_pandas_object(x).values.tobytes()
                    ).hexdigest(),
                    mask=hashlib.sha256(
                        x.isna().values.tobytes() + q.isna().values.tobytes()
                    ).hexdigest(),
                )
                methods = ("native", "median", "indicator", "augmented", "pr12", "multiple")
                if group in ("large", "wide"):
                    # Native is already measured by the matched generalization job.
                    methods = methods[1:]
                for method in methods:

                    def score(run):
                        run.cache = cache
                        run.training_states = states
                        z, u = augment(x, y, q.isna()) if method == "augmented" else (x, y)
                        arm = "native" if method == "augmented" else method
                        return evaluate(run, z, q, u, v, t["official_metric"], arm, seed)

                    measure(dict(**meta, method=method), score)
            except Exception as e:
                record(dataset=name, shift=left + "-" + right, seed=seed, error=str(e)[:200])


if __name__ == "__main__":
    main()
