"""Row-local projection for predictor gaps unsupported by observed training labels."""

import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from .adapter import ColumnBatch
from .common import ROOT, measure, record
from .inductive import reconstruction, shard
from .rq2 import load, mask


def groups(x, q):
    if not x.columns.equals(q.columns):
        raise ValueError("Schema mismatch")
    present = x.notna().to_numpy()
    missing = q.isna().to_numpy()
    for j, c in enumerate(x):
        rows = np.flatnonzero(missing[:, j])
        if not len(rows):
            continue
        supported = present[present[:, j]].all(axis=0)
        supported[j] = False
        drops = missing[rows] & supported
        keep = (drops.sum(1) >= max(2, 0.15 * x.shape[1])) & (drops.sum(1) < x.shape[1] - 1)
        drops[~keep] = False
        patterns, index = np.unique(drops, axis=0, return_inverse=True)
        for i, p in enumerate(patterns):
            yield c, tuple(x.columns[p]), q.index[rows[index == i]]


def project(run, model, x, q):
    tasks = list(groups(x, q))
    changed = sum(len(idx) for _, drop, idx in tasks if drop)
    if not changed:
        return None, 0
    out = q.copy()
    # Rows are grouped only to batch identical feature projections.
    for drop in dict.fromkeys(d for _, d, _ in tasks):
        context = x.drop(columns=list(drop))
        cats = [j for j, c in enumerate(context) if not pd.api.types.is_numeric_dtype(context[c])]
        selected = {c: idx for c, d, idx in tasks if d == drop}
        rows = q.index[q.index.isin(np.concatenate(list(selected.values())))]
        pred = model.predict(
            run, context, cats, 1, query_frame=q.loc[rows, context.columns], targets=set(selected)
        )
        for c, idx in selected.items():
            out.loc[idx, c] = pred.loc[idx, c]
    if out.isna().to_numpy().any():
        raise ValueError("Incomplete projection")
    for c in q:
        ok = q[c].notna()
        np.testing.assert_array_equal(out.loc[ok, c].to_numpy(), q.loc[ok, c].to_numpy())
    return out, changed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("partition", choices=["small", "large", "wide"])
    target = parser.parse_args().partition
    model = ColumnBatch()
    for t in json.loads((ROOT / "tabarena_manifest.json").read_text())["tasks"]:
        name = t["dataset_name"]
        if (
            not t["eligible"]
            or {"pilot": "small", "regular": "small"}.get(shard(name), shard(name)) != target
        ):
            continue
        try:
            a, b, _, _, sha = load(t)
            for pattern in ("mcar10", "mcar30", "mar30", "block30"):
                for seed in range(3):
                    x = mask(a, a, pattern, seed)
                    q = mask(a, b, pattern, seed + 1000)

                    def evaluate(run):
                        out, count = project(run, model, x, q)
                        scores = {} if out is None else reconstruction(x, q, b, out)
                        return dict(projected=count, **scores)

                    measure(
                        dict(
                            dataset=name,
                            shift=pattern,
                            seed=seed,
                            method="projection",
                            split=sha,
                            mask=hashlib.sha256(
                                x.isna().values.tobytes() + q.isna().values.tobytes()
                            ).hexdigest(),
                        ),
                        evaluate,
                    )
        except Exception as e:
            record(dataset=name, error=str(e)[:200])


if __name__ == "__main__":
    main()
