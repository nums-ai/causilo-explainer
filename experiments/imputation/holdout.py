"""QDMAC replication roster, arXiv 2612.00821 Table 1. Only run after policy freeze."""

import hashlib

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import squareform
from sklearn.model_selection import train_test_split

from .common import measure, record
from .policy import select
from .rq2 import evaluate

IDS = [29, 38, 46, 188, 458, 1049, 1050, 1063, 1067, 1068, 1480, 1485, 1497, 1501, 6332]
NATURAL = {29, 38, 188, 6332}


def panels(x):
    coded = x.copy()
    for c in x:
        if not pd.api.types.is_numeric_dtype(x[c]):
            coded[c] = (
                x[c].map({k: i for i, k in enumerate(sorted(x[c].dropna().unique()))}).astype(float)
            )
    dist = (1 - coded.corr(method="spearman").abs()).fillna(1).to_numpy(copy=True)
    np.fill_diagonal(dist, 0)
    groups = cut_tree(linkage(squareform(dist, checks=False), method="average"), n_clusters=5).ravel()
    for g in range(5):
        if (groups == g).sum() != 1:
            continue
        donor = np.flatnonzero(np.bincount(groups)[groups] > 2)
        groups[donor[dist[groups == g][:, donor].argmin()]] = g
    assert np.bincount(groups).min() >= 2
    return groups


def dropout(a, b, seed):
    groups = panels(a)
    rng = np.random.default_rng(seed)
    hidden = np.vstack(
        [np.isin(groups, rng.choice(5, int(rng.integers(1, 4)), replace=False)) for _ in range(len(b))]
    )
    return b.mask(hidden)


def load(identifier):
    import openml

    ds = openml.datasets.get_dataset(identifier, download_data=True)
    assert int(ds.version) == (2 if identifier == 6332 else 1)
    x, y, cats, _ = ds.get_data(target=ds.default_target_attribute, dataset_format="dataframe")
    assert y.name not in x and y.notna().all()
    return x.astype({c: object if flag else float for c, flag in zip(x, cats)}), y, ds.licence


def policy(run, a, q, u, v, shift, seed):
    def corrupt(train, rows, pattern, seed):
        return dropout(train, rows, seed) if pattern == "panel" else rows

    best, info = select(
        run,
        a,
        u,
        "log_loss",
        ("natural", shift),
        seed,
        ("native", "median", "indicator", "pr12", "multiple"),
        evaluate,
        corrupt,
    )
    return {**info, **evaluate(run, a, q, u, v, "log_loss", best, seed)}


def main():
    for identifier in IDS:
        try:
            x, y, license_name = load(identifier)
            for seed in range(20, 25):
                a, b, u, v = train_test_split(x, y, test_size=0.25, stratify=y, random_state=seed)
                for shift in ["panel", "natural"] if identifier in NATURAL else ["panel"]:
                    q = dropout(a, b, seed) if shift == "panel" else b
                    for method in ("native", "median", "indicator", "pr12", "multiple", "policy"):
                        meta = dict(
                            dataset=str(identifier),
                            license=license_name,
                            shift=shift,
                            method=method,
                            seed=seed,
                            overlap=identifier == 46,
                            mask=hashlib.sha256(q.isna().values.tobytes()).hexdigest(),
                            split=hashlib.sha256(a.index.to_numpy().tobytes()).hexdigest(),
                        )
                        if method == "policy":
                            measure(meta, lambda r: policy(r, a, q, u, v, shift, seed))
                            continue
                        measure(meta, lambda r: evaluate(r, a, q, u, v, "log_loss", method, seed))
        except Exception as e:
            record(dataset=str(identifier), error=str(e)[:200])


if __name__ == "__main__":
    main()
