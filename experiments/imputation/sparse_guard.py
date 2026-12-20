"""Replay a pre-inference support check from visible masks and verified scores."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .common import ROOT
from .frozen_peer_report import arena, checked, external, summarize
from .holdout import dropout, load
from .rq2 import load as arena_load
from .rq2 import mask


def skip(train, query):
    if not train.columns.equals(query.columns) or any(
        d != np.dtype(bool) for d in (*train.dtypes, *query.dtypes)
    ):
        raise ValueError("Expected aligned masks")
    a, b = train.mean().to_numpy(), query.mean().to_numpy()
    narrow = (np.maximum(a, b) >= 0.01).mean() < 0.5
    familiar = np.maximum(b - a, 0).mean() < 0.05
    return bool(familiar and (narrow or max(a.mean(), b.mean()) < 0.05))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    root = Path("experiments/runs")
    d = checked(root, "peer_external")
    control = d[d.panel.eq("arena")]
    scores = arena(root, control).reset_index()
    affected = pd.concat([checked(root, "frozen_peer"), control, checked(root, "companion_down")])
    affected = affected[affected.method.ne("preserve")]
    tasks = {
        t["dataset_name"]: t
        for t in json.loads((ROOT / "tabarena_manifest.json").read_text())["tasks"]
        if t["eligible"]
    }
    changes = []
    for name, group in affected.groupby("dataset"):
        a, b, _, _, sha = arena_load(tasks[name])
        for r in group.itertuples():
            left, right = r.shift.split("-")
            train = mask(a, a, left, r.seed).isna()
            query = mask(a, b, right, r.seed + 1000).isna()
            assert sha == r.split and digest(train.values.tobytes() + query.values.tobytes()) == r.mask
            if skip(train, query):
                changes.append((name, r.shift, r.seed))
    print("arena changes", changes)
    for name, shift, seed in changes:
        idx = scores.dataset.eq(name) & scores["shift"].eq(shift) & scores.seed.eq(seed)
        assert idx.sum() == 1
        scores.loc[idx, "peer"] = scores.loc[idx, "native"]
    for original in (False, True):
        summarize(
            scores[scores["shift"].eq("original-original") == original].set_index(
                ["dataset", "shift", "seed"]
            )
        )
    panel = d[d.panel.ne("arena")].copy()
    for (label, identifier), group in panel.groupby(["panel", "dataset"]):
        x, y, _ = load(int(identifier), label + "_manifest.json")
        for r in group.itertuples():
            a, b, _, _ = train_test_split(x, y, test_size=0.25, stratify=y, random_state=r.seed)
            q = dropout(a, b, r.seed) if r.shift == "panel" else b
            assert digest(a.index.to_numpy().tobytes()) == r.split
            assert digest(q.isna().values.tobytes()) == r.mask
            panel.loc[r.Index, "skip"] = skip(a.isna(), q.isna())
    print(panel.groupby(["panel", "shift"]).skip.sum())
    # Replace only decisions where the conditional would have run.
    from .fixed_report import KEYS
    from .paired import read, repair_primary

    native = pd.concat(
        [repair_primary(read(root, "external_primary"), read(root, "boolfix")), read(root, "fresh")]
    )
    baseline = native.query("method=='native'").set_index(KEYS).loss
    panel.dataset = panel.dataset.astype(int)
    panel = panel.set_index(KEYS)
    use = panel["skip"].eq(True) & panel.active.eq(True)
    panel.loc[use, "loss"] = baseline.loc[panel.index[use]]
    external(root, panel.reset_index())


if __name__ == "__main__":
    main()
