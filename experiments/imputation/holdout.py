"""QDMAC replication roster, arXiv 2612.00821 Table 1. Only run after policy freeze."""

import argparse
import hashlib
import io
import json

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import squareform
from sklearn.model_selection import train_test_split

from .batch_policy import choose
from .common import ROOT, fetch, measure, record
from .gate import evaluate_gate
from .hybrid import adaptive
from .rq2 import evaluate, policy_score
from .specialist import evaluate_specialist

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


def load(identifier, manifest="holdout_manifest.json"):
    z = json.loads((ROOT / manifest).read_text())[str(identifier)]
    blob = fetch(z["url"])
    if hashlib.sha256(blob).hexdigest() != z["sha256"]:
        raise ValueError("OpenML input changed")
    t = pd.read_parquet(io.BytesIO(blob))
    x = t.drop(columns=z["exclude"] + [z["target"]])
    y = t[z["target"]]
    assert y.name not in x and y.notna().all()
    return x.astype({c: object if c in z["categorical"] else float for c in x}), y, z["license"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "arm",
        choices=[
            "primary",
            "fixed",
            "oof",
            "boolfix",
            "emptyfix",
            "staged",
            "cheap",
            "half",
            "fresh",
            "freshfixed",
        ],
    )
    arm = parser.parse_args().arm
    cache = {}
    fresh = arm in ("fresh", "freshfixed")
    manifest = "fresh_manifest.json" if fresh else "holdout_manifest.json"
    roster = (
        list(map(int, json.loads((ROOT / manifest).read_text())))
        if fresh
        else IDS + [25, 55, 13, 56, 15, 24]
    )
    if fresh:
        assert len(roster) == 15 and set(roster).isdisjoint(IDS + [25, 55, 13, 56, 15, 24])
        arm = "half" if arm == "fresh" else "fixed"
    for identifier in roster:
        if arm == "emptyfix" and identifier != 38:
            continue
        if arm == "boolfix" and identifier not in (1049, 1050, 1067, 1068):
            continue
        try:
            x, y, license_name = load(identifier, manifest)
            for seed in range(20, 25):
                a, b, u, v = train_test_split(x, y, test_size=0.25, stratify=y, random_state=seed)
                shifts = ["panel"] if fresh or identifier in IDS else []
                if (
                    identifier in (23381, 40966)
                    if fresh
                    else identifier in NATURAL or identifier not in IDS
                ):
                    shifts.append("natural")
                for shift in shifts:
                    hidden = injected_mask(a, b, seed) if shift == "panel" else None
                    q = b.mask(hidden) if hidden is not None else b
                    selection = {}
                    if arm in ("staged", "cheap", "half"):
                        methods = ["native", "staged"] if seed % 2 == 0 else ["staged", "native"]
                    elif arm == "boolfix":
                        assert pd.api.types.is_bool_dtype(u)
                        methods = ["native", "adaptive"] if seed % 2 == 0 else ["adaptive", "native"]
                        methods.append("specialist")
                    elif arm == "primary":
                        methods = ["native", "adaptive"]
                        if seed % 2:
                            methods.reverse()
                        methods.extend(["gate", "specialist"])
                        if hidden is not None:
                            methods.append("qdmac_causilo")
                    elif arm in ("fixed", "emptyfix"):
                        methods = ["median", "indicator", "pr12", "multiple"]
                    else:
                        methods = ["policy", "batch_raw", "batch_thin"]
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

                        def score(run):
                            run.cache = cache
                            if arm == "emptyfix":
                                use = a.notna().any()
                                if use.all() or not use.any():
                                    raise ValueError("Unexpected empty-column recovery scope")
                                return dict(
                                    dropped=int((~use).sum()),
                                    **evaluate(
                                        run, a.loc[:, use], q.loc[:, use], u, v, "log_loss", method, seed
                                    ),
                                )
                            args = run, a, q, u, v, "log_loss"
                            if method == "staged":
                                from .staged import staged

                                return staged(
                                    *args, selection, cheap=arm in ("cheap", "half"), half=arm == "half"
                                )
                            if method == "qdmac_causilo":
                                return evaluate(
                                    run,
                                    align_context(a, u, hidden, seed),
                                    q,
                                    u,
                                    v,
                                    "log_loss",
                                    "native",
                                    seed,
                                )
                            if method.startswith("batch_"):
                                return evaluate_batch(run, a, q, u, v, seed, method == "batch_thin")
                            strategies = {
                                "policy": policy_score,
                                "gate": evaluate_gate,
                                "specialist": evaluate_specialist,
                                "adaptive": adaptive,
                            }
                            if method in strategies:
                                return strategies[method](*args)
                            return evaluate(*args, method, seed)

                        measure(
                            meta, score, repeats=20 if method in ("native", "adaptive", "staged") else 0
                        )
        except Exception as e:
            record(dataset=str(identifier), error=str(e)[:200])


if __name__ == "__main__":
    main()
