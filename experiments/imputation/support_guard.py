"""Use the existing probability floor for sparse or concentrated familiar masks."""

import numpy as np


def concentrated(train, query):
    from .sparse_guard import skip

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
        if len(x) > 4096:
            from .specialist import predict as single

            return single(run, x, q, y, metric, adapt=False)[0], dict(path="early")
        return forecast(run, x, q, y)
    return fallback(run, x, q, y, metric, pool)


def audit(early=False):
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
    raw["early"] = False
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
                bypass = early and len(a) > 4096
                raw.at[key, "early"] = bypass
                raw.at[key, "loss"] = risk.at[key, "variants"]["base" if bypass else "capped"]["loss"]
    from .paired import interval

    for label, subset in raw.query("shift=='natural'").groupby("panel"):
        controls = risk.loc[subset.index].variants
        active = controls.notna()
        if (
            not active.equals(subset.protected)
            or not prior.loc[subset.index[~active], "calls"].eq(1).all()
        ):
            raise ValueError("Unexpected native path")
        norm = prior.loss.loc[subset.index].copy()
        norm.loc[active] = controls[active].map(lambda v: v["base"]["loss"])
        delta = 1 - subset.loss / norm
        print(
            "normalized",
            label,
            interval(delta),
            "wins",
            int((delta.groupby("dataset").mean() > 0).sum()),
        )
    print(raw.groupby(["panel", "shift"])[["protected", "early"]].sum())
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


def timing(early=False):
    from pathlib import Path

    import pandas as pd

    from .fixed_report import KEYS
    from .frozen_peer_report import checked
    from .paired import read, repair_primary

    root = Path("experiments/runs")
    outcomes = checked(root, "guardtime")
    reference = checked(root, "risk_external").query("shift=='natural' and seed==20").set_index(KEYS)
    prior = checked(root, "peer_external").query("shift=='natural' and seed==20").copy()
    prior.dataset = prior.dataset.astype(int)
    prior = prior.set_index(KEYS)
    raw = pd.concat(
        [repair_primary(read(root, "external_primary"), read(root, "boolfix")), read(root, "fresh")]
    )
    native = raw.query("method=='native' and shift=='natural' and seed==20").set_index(KEYS)
    if len(reference) != 12 or len(outcomes) != 24 or not reference.index.is_unique:
        raise ValueError("Missing time samples")
    a = reference.variants.notna()
    expected = prior.loss.reindex(reference.index).copy()
    expected.loc[a] = reference.loc[a, "variants"].map(lambda v: v["capped"]["loss"])
    normalized = prior.loss.reindex(reference.index).copy()
    if not prior.loc[reference.index[~a], "calls"].eq(1).all():
        raise ValueError("Ambiguous native replay")
    normalized.loc[a] = reference.loc[a, "variants"].map(lambda v: v["base"]["loss"])
    if early:
        update = checked(root, "early")
        preserved = update.method.eq("preserve")
        changed = update.loc[~preserved]
        if (
            not update.loc[preserved, "replay"].eq("guardtime").all()
            or not changed.training_rows.gt(4096).all()
        ):
            raise ValueError("Unverified routing")
        keys = changed[changed.method.eq("guarded")].set_index(KEYS).index
        if not keys.is_unique or not keys.append(
            update.loc[preserved].set_index(KEYS).index
        ).sort_values().equals(reference.index.sort_values()):
            raise ValueError("Unexpected substitution")
        expected.loc[keys] = normalized.loc[keys]
        print("new pairs", len(keys))
        outcomes = pd.concat([outcomes.loc[~outcomes.set_index(KEYS).index.isin(keys)], changed])
    times = {}
    for arm, loss in (("native", normalized), ("guarded", expected)):
        d = outcomes[outcomes.method.eq(arm)].set_index(KEYS)
        if not d.index.sort_values().equals(reference.index.sort_values()):
            raise ValueError("Different natural timing masks")
        d = d.loc[reference.index]
        np.testing.assert_array_equal(d.loss, loss.loc[reference.index])
        if arm == "native":
            old = native.loss.loc[reference.index]
            print(
                "historical native max absolute, relative",
                abs(d.loss - old).max(),
                abs(d.loss / old - 1).max(),
                "mismatches",
                int((~np.isclose(d.loss, old, rtol=1e-5, atol=1e-10)).sum()),
            )
        times[arm] = np.array(d.warm_seconds.to_list())
        if times[arm].shape != (12, 20) or not np.isfinite(times[arm]).all() or (times[arm] <= 0).any():
            raise ValueError("Invalid warm timings")
        print(arm, "first max", d.seconds.max(), "peak", d.peak.max(), "calls", d.calls.max())
    for panel in ("holdout", "fresh"):
        active = reference.panel.eq(panel).to_numpy()
        a, b = [np.quantile(times[k][active], 0.95) for k in ("native", "guarded")]
        print(panel, a, b, b / a)


if __name__ == "__main__":
    import sys

    (timing if "--warm" in sys.argv else audit)(early="--early" in sys.argv)
