"""Share completed frames between reconstruction and prediction on wide tasks."""

import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from .adapter import ColumnBatch
from .binary import complete
from .common import ROOT, measure
from .expand import conditions
from .inductive import reconstruction
from .rq2 import evaluate, load, mask
from .supplement import augment


def plan(draws):
    cases = list(conditions("wide", 0))
    if not draws:
        cases.extend((seed, "block30", "block30") for seed in range(3))
    for seed, left, right in cases:
        # The MCAR10 seed-zero reconstruction is owned by 14528.
        reconstruct = left == right != "original" and (seed, left) != (0, "mcar10")
        downstream = left != "block30"
        if draws:
            yield seed, left, right, "multiple", False, True
            continue
        if downstream:
            for arm in ("indicator", "augmented"):
                yield seed, left, right, arm, False, True
        for arm in ("median", "pr12"):
            yield seed, left, right, arm, reconstruct, downstream
        if reconstruct:
            yield seed, left, right, "observed", True, False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", type=int, choices=[363677, 363683])
    parser.add_argument("--draws", action="store_true")
    parser.add_argument("--seed", type=int, choices=[0, 1, 2])
    args = parser.parse_args()
    t = next(
        t
        for t in json.loads((ROOT / "tabarena_manifest.json").read_text())["tasks"]
        if t["task_id"] == args.task
    )
    a, b, y, v, sha = load(t)
    cats = [j for j, c in enumerate(a) if not pd.api.types.is_numeric_dtype(a[c])]
    model = ColumnBatch()
    cache = {}
    previous = None
    for seed, left, right, method, recon, down in sorted(
        plan(args.draws), key=lambda row: (row[0], row[1])
    ):
        if args.seed is not None and args.seed != seed:
            continue
        if previous != (seed, left):
            previous = (seed, left)
            states = {}
        x = mask(a, a, left, seed)
        q = mask(a, b, right, 1000 + seed)
        binary = (
            all(pd.api.types.is_object_dtype(dtype) for dtype in x.dtypes)
            and x.isin(["0", "1"]).where(x.notna(), True).all().all()
        )
        meta = dict(
            dataset=t["dataset_name"],
            seed=seed,
            shift=left + "-" + right,
            method=method,
            split=sha,
            recon=recon,
            down=down,
            binary=bool(binary),
            mask=hashlib.sha256(x.isna().values.tobytes() + q.isna().values.tobytes()).hexdigest(),
            train_hash=hashlib.sha256(pd.util.hash_pandas_object(x).values.tobytes()).hexdigest(),
        )

        def score(run):
            run.cache = cache
            metric = t["official_metric"]
            if method == "multiple":
                run.training_states = states
                if binary:
                    standard = run.complete

                    def draw(context, query, arm, seed):
                        if arm == "draw":
                            return complete(run, context, query, arm, seed)
                        return standard(context, query, arm, seed)

                    run.complete = draw
                return evaluate(run, x, q, y, v, metric, method, seed)
            if method == "augmented":
                z, u = augment(x, y, q.isna())
                return evaluate(run, z, q, u, v, metric, "native", seed)
            arm = "reuse" if method == "pr12" else method
            if binary and arm in ("observed", "reuse"):
                z, pred = complete(run, x, q, arm)
            elif arm == "observed":
                z, pred = x, model.predict(run, x, cats, 1, query_frame=q)
            else:
                z, pred = run.complete(x, q, arm)
            if pred.isna().to_numpy().any():
                raise ValueError("Incomplete query")
            for c in q:
                keep = q[c].notna()
                np.testing.assert_array_equal(q.loc[keep, c].to_numpy(), pred.loc[keep, c].to_numpy())
            result = reconstruction(x, q, b, pred) if recon else {}
            if down:
                result.update(evaluate(run, z, pred, y, v, metric, "native", seed))
            return result

        measure(meta, score)


if __name__ == "__main__":
    main()
