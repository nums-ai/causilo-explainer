"""Integrate downstream predictions over feature-matched training donors."""

import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from .common import ROOT, measure, record
from .latent_down import reference
from .rq2 import EXTRA, PILOT, SHIFTS, load, loss_metrics, mask
from .specialist import predict


def donor_indices(x, q, device):
    import torch

    rng = np.random.default_rng(42)
    subset = rng.choice(len(x), min(len(x), 2048), replace=False)
    positions = np.sort(rng.choice(x.shape[1], min(x.shape[1], 64), replace=False))
    features = []
    flags = []
    for j in positions:
        c = x.columns[j]
        train = x[c].dropna()
        if train.empty:
            continue
        values = pd.concat([x[c].iloc[subset], q[c]], ignore_index=True)
        present = values.notna().to_numpy()
        if pd.api.types.is_numeric_dtype(train):
            z = values.to_numpy(float)
            ordered = np.sort(train.to_numpy(float))
            rank = (np.searchsorted(ordered, z, "left") + np.searchsorted(ordered, z, "right")) / len(
                train
            ) - 1
            block = rank[:, None] * np.sqrt(1.5)
        else:
            idx = train.value_counts().index[:24]
            block = (idx.get_indexer(values)[:, None] == np.arange(len(idx))).astype(float) / np.sqrt(2)
        block[~present] = 0
        features.append(block)
        flags.append(present)
    if not flags:
        raise ValueError("No donor evidence")

    def gpu(a):
        return torch.as_tensor(a, device=device, dtype=torch.float32)

    n = len(subset)
    z = gpu(np.hstack(features))
    valid = gpu(np.column_stack(flags))
    widths = [f.shape[1] for f in features]
    sq = gpu(np.column_stack([(v * v).sum(1) for v in features]))
    assert z.shape[1] == sum(widths)
    neighbors = []
    for i in range(n, len(z), 512):
        v = valid[i : i + 512]
        distances = sq[i : i + 512] @ valid[:n].T + v @ sq[:n].T - 2 * z[i : i + 512] @ z[:n].T
        # Penalize donors without measurements where the query is observed.
        distances += v @ (1 - valid[:n]).T
        neighbors.append(distances.topk(min(16, n), largest=False).indices.cpu().numpy())
    return subset[np.vstack(neighbors)]


def views(x, q, idx):
    copies = []
    for k in (0, 2, 6, 14):
        donor = x.iloc[idx[:, min(k, idx.shape[1] - 1)]].copy()
        donor.index = q.index
        copies.append(q.where(q.notna(), donor))
    return pd.concat(copies, ignore_index=True)


def integrate(run, x, q, y, metric):
    ref = reference(run, x, q, y, metric)
    active = np.flatnonzero(q.isna().any(axis=1))
    # Bound both the distance calculation and the extra prediction workload.
    if len(active) > 2048:
        active = np.random.default_rng(42).choice(active, 2048, replace=False)
    other = ref.copy()
    if len(active):
        rows = q.iloc[active]
        idx = donor_indices(x, rows, os.getenv("IMPUTE_DEVICE", "cuda"))
        aug = views(x, rows, idx)
        p = predict(run, x, aug, y, metric, adapt=False)[0]
        other[active] = p.reshape(4, len(active), *p.shape[1:]).mean(0)
    return ref, other, len(active)


def case(t):
    a, b, y, v, sha = load(t)
    cache = {}
    start = time.monotonic()
    for seed in range(3):
        for left, right in SHIFTS + EXTRA:
            if left == right == "original":
                continue
            x = mask(a, a, left, seed)
            q = mask(a, b, right, seed + 1000)
            meta = dict(
                dataset=t["dataset_name"],
                shift=left + "-" + right,
                seed=seed,
                split=sha,
                method="donor_down",
                mask=hashlib.sha256(x.isna().values.tobytes() + q.isna().values.tobytes()).hexdigest(),
            )
            if time.monotonic() - start > 250:
                record(**meta, error="budget")
                continue

            def score(run):
                run.cache = cache
                metric = t["official_metric"]
                ref, p, n = integrate(run, x, q, y, metric)
                results = {
                    k: loss_metrics(ref * (1 - w) + p * w, v, y, metric)
                    for k, w in [("router", 0), ("light", 0.15), ("half", 0.5), ("donor", 1)]
                }
                return dict(variants=results, donor_rows=n)

            measure(meta, score, repeats=int(seed == 0))


if __name__ == "__main__":
    tasks = [
        t
        for t in json.loads((ROOT / "tabarena_manifest.json").read_text())["tasks"]
        if t["eligible"] and t["dataset_name"] in PILOT
    ]
    if len(sys.argv) > 1:
        case(tasks[int(sys.argv[1])])
    else:
        for i, t in enumerate(tasks):
            try:
                subprocess.run(
                    [sys.executable, "-u", "-m", "experiments.imputation.donor_down", str(i)],
                    check=True,
                    timeout=290,
                )
            except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
                record(dataset=t["dataset_name"], method="donor_down", error=type(exc).__name__)
