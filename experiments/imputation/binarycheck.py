"""Probe three binary paths on a full-width slice, untouched labels outside eight columns."""

import json
import time

import numpy as np

from .adapter import ColumnBatch
from .binary import complete
from .common import ROOT, measure
from .rq2 import load, mask


def main():
    task = next(
        t
        for t in json.loads((ROOT / "tabarena_manifest.json").read_text())["tasks"]
        if t["dataset_name"] == "hiva_agnostic"
    )
    a, b, _, _, sha = load(task)
    x = mask(a, a, "mcar10", 1)
    q = mask(a, b, "mcar10", 1001)
    cols = x.columns[:8]
    other = x.columns[8:]
    defaults = {c: x[c].dropna().value_counts(sort=False).idxmax() for c in other}
    for method in ("observed", "reuse", "draw"):
        # Do not expose hidden cells in the columns outside this timing slice.
        train = x if method == "observed" else x.fillna(defaults)
        query = q.fillna(defaults)

        def compare(run):
            import torch

            start = time.perf_counter()
            if method == "observed":
                reference = (
                    train,
                    ColumnBatch().predict(run, train, list(range(x.shape[1])), 1, query_frame=query),
                )
            else:
                reference = run.complete(train, query, method)
            torch.cuda.synchronize()
            ref = time.perf_counter() - start
            start = time.perf_counter()
            result = complete(run, train, query, method)
            torch.cuda.synchronize()
            fast = time.perf_counter() - start
            for left, right in zip(reference, result):
                np.testing.assert_array_equal(
                    left.loc[:, cols].fillna("?").to_numpy(), right.loc[:, cols].fillna("?").to_numpy()
                )
            return dict(reference_seconds=ref, fast_seconds=fast, targets=len(cols))

        measure(
            dict(dataset=task["dataset_name"], shift="mcar10", seed=1, split=sha, method=method), compare
        )


if __name__ == "__main__":
    main()
