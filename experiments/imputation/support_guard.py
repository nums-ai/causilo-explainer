"""Use the existing probability floor for sparse or concentrated familiar masks."""

import numpy as np

from .sparse_guard import skip


def concentrated(train, query):
    if skip(train, query):
        return True
    a, b = train.mean().to_numpy(), query.mean().to_numpy()
    rates = np.maximum(a, b)
    # Inverse Simpson concentration as a fraction of available columns.
    effective = rates.mean() ** 2 / max(np.mean(rates**2), 1e-12)
    return bool(np.maximum(b - a, 0).mean() < 0.05 and effective < 0.75)


def use_floor(x, q, y, metric):
    from .frozen_peer import eligible
    from .record_match import path

    if metric == "rmse":
        return False
    train, query = x.isna(), q.isna()
    return (
        path(train, query, y.nunique()) == "small"
        and concentrated(train, query)
        and eligible(x, q, y, metric)
    )


def predict(run, x, q, y, metric, pool):
    from .calendar_peer import predict as fallback
    from .transfer import forecast

    if use_floor(x, q, y, metric):
        return forecast(run, x, q, y)
    return fallback(run, x, q, y, metric, pool)


def audit():
    import hashlib
    import json
    from pathlib import Path

    from sklearn.model_selection import train_test_split

    from .common import ROOT
    from .fixed_report import KEYS
    from .frozen_peer_report import checked, external
    from .holdout import dropout, load
    from .rq2 import load as arena
    from .rq2 import mask

    root = Path("experiments/runs")
    raw = checked(root, "calendar_external").set_index(KEYS)
    risk = checked(root, "risk_external").set_index(KEYS)
    prior = checked(root, "peer_external").query("panel!='arena'").copy()
    prior.dataset = prior.dataset.astype(int)
    prior = prior.set_index(KEYS)
    if (
        len(raw) != 210
        or not raw.index.is_unique
        or not raw.index.sort_values().equals(risk.index.sort_values())
    ):
        raise ValueError("Unmatched external inputs")
    replay = raw.method.eq("preserve")
    if (
        not raw.loss.isna().equals(replay)
        or not raw.loc[replay, "replay"].eq("peer_external").all()
        or prior.loc[raw.index[replay], "active"].any()
    ):
        raise ValueError("Unexpected fallback")
    raw["loss"] = raw.loss.fillna(prior.loss)
    raw["protected"] = False
    for (label, identifier), rows in raw.groupby(["panel", "dataset"]):
        x, y, _ = load(identifier, label + "_manifest.json")
        for key in rows.index:
            _, shift, seed, digest, split, _ = key
            a, b, u, _ = train_test_split(x, y, test_size=0.25, stratify=y, random_state=seed)
            q = dropout(a, b, seed) if shift == "panel" else b
            if (
                hashlib.sha256(a.index.to_numpy().tobytes()).hexdigest() != split
                or hashlib.sha256(q.isna().values.tobytes()).hexdigest() != digest
            ):
                raise ValueError("Changed holdout")
            if use_floor(a, q, u, "log_loss"):
                if risk.at[key, "stable"] != 1:
                    raise ValueError("Wrong floor")
                raw.at[key, "protected"] = True
                raw.at[key, "loss"] = risk.at[key, "variants"]["capped"]["loss"]
    print(raw.groupby(["panel", "shift"]).protected.sum())
    external(root, raw.reset_index())
    trials = checked(root, "calendar_peer").set_index(KEYS)
    changes = []
    tasks = {
        t["dataset_name"]: t
        for t in json.loads((ROOT / "tabarena_manifest.json").read_text())["tasks"]
        if t["eligible"]
    }
    for name, rows in trials.groupby("dataset"):
        t = tasks[name]
        a, b, y, _, sha = arena(t)
        for key in rows.index:
            _, shift, seed, digest, split, _ = key
            left, right = shift.split("-")
            x = mask(a, a, left, seed)
            q = mask(a, b, right, seed + 1000)
            if (
                sha != split
                or hashlib.sha256(x.isna().values.tobytes() + q.isna().values.tobytes()).hexdigest()
                != digest
            ):
                raise ValueError("Changed TabArena")
            if use_floor(x, q, y, t["official_metric"]):
                changes.append(key[:3])
        print(name, len(changes), flush=True)
    print("Checked", len(trials), "changes", changes)


if __name__ == "__main__":
    audit()
