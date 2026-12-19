"""QDMAC replication roster, arXiv 2612.00821 Table 1. Only run after policy freeze."""

import hashlib

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import squareform
from sklearn.model_selection import train_test_split

from .batch_policy import choose
from .common import measure, record
from .rq2 import evaluate, policy_score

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


def injected_mask(a, b, seed):
    groups = panels(a)
    rng = np.random.default_rng(seed)
    hidden = np.vstack(
        [np.isin(groups, rng.choice(5, int(rng.integers(1, 4)), replace=False)) for _ in range(len(b))]
    )
    return hidden


def dropout(a, b, seed):
    return b.mask(injected_mask(a, b, seed))


def align_context(a, labels, hidden, seed):
    """QDMAC classwise largest-remainder assignment using injected signatures only."""
    signatures, counts = np.unique(hidden, axis=0, return_counts=True)
    rng = np.random.default_rng(seed)
    assigned = np.zeros(a.shape, dtype=bool)
    if not a.index.equals(labels.index):
        raise ValueError("Label alignment")
    for label in labels.unique():
        rows = np.flatnonzero(labels.to_numpy() == label)
        exact = len(rows) * counts / len(hidden)
        sizes = np.floor(exact).astype(int)
        order = np.argsort(sizes - exact, kind="stable")
        sizes[order[: len(rows) - sizes.sum()]] += 1
        assigned[rng.permutation(rows)] = np.repeat(signatures, sizes, axis=0)
    return a.mask(assigned)


def evaluate_batch(run, a, q, u, v, seed, calibrated):
    choice, meta = choose(run, a, u, q.isna(), "log_loss", calibrate=calibrated)
    return {**meta, **evaluate(run, a, q, u, v, "log_loss", choice, seed)}


def load(identifier):
    import openml

    ds = openml.datasets.get_dataset(identifier, download_data=True)
    assert int(ds.version) == (2 if identifier == 6332 else 1)
    x, y, cats, _ = ds.get_data(target=ds.default_target_attribute, dataset_format="dataframe")
    assert y.name not in x and y.notna().all()
    return x.astype({c: object if flag else float for c, flag in zip(x, cats)}), y, ds.licence


def main():
    for identifier in IDS + [25, 55, 13, 56, 15, 24]:
        try:
            x, y, license_name = load(identifier)
            for seed in range(20, 25):
                a, b, u, v = train_test_split(x, y, test_size=0.25, stratify=y, random_state=seed)
                shifts = ["panel"] if identifier in IDS else []
                if identifier in NATURAL or identifier not in IDS:
                    shifts.append("natural")
                for shift in shifts:
                    hidden = injected_mask(a, b, seed) if shift == "panel" else None
                    q = b.mask(hidden) if hidden is not None else b
                    methods = [
                        "native",
                        "median",
                        "indicator",
                        "pr12",
                        "multiple",
                        "policy",
                        "batch_raw",
                        "batch_thin",
                    ]
                    if hidden is not None:
                        methods.append("qdmac_causilo")
                    for method in methods:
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
                        if method == "qdmac_causilo":
                            measure(
                                meta,
                                lambda r: evaluate(
                                    r,
                                    align_context(a, u, hidden, seed),
                                    q,
                                    u,
                                    v,
                                    "log_loss",
                                    "native",
                                    seed,
                                ),
                            )
                            continue
                        if method.startswith("batch_"):
                            measure(
                                meta,
                                lambda r: evaluate_batch(r, a, q, u, v, seed, method == "batch_thin"),
                            )
                            continue
                        if method == "policy":
                            measure(meta, lambda r: policy_score(r, a, q, u, v, "log_loss"))
                            continue
                        measure(meta, lambda r: evaluate(r, a, q, u, v, "log_loss", method, seed))
        except Exception as e:
            record(dataset=str(identifier), error=str(e)[:200])


if __name__ == "__main__":
    main()
