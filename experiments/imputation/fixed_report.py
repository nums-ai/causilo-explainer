"""Matched RQ2 fixed comparators. Never impute missing outcomes of retired runs."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .paired import KEY, downstream, interval, read
from .router_report import joined

FIXED = ["native", "median", "indicator", "pr12", "multiple"]
KEYS = KEY + ["mask", "split", "device"]


def audit(data):
    if data.duplicated(KEY).any() or (data.native <= 0).any():
        raise ValueError("Invalid controls")
    if data[FIXED + ["router", "adaptive", "augmented"]].isna().any().any():
        raise ValueError("Incomplete fixed comparisons")
    ratios = data.set_index(KEY)[FIXED + ["router", "adaptive", "augmented"]]
    ratios = ratios.div(ratios.native, axis=0)
    fixed = ratios[FIXED].groupby("dataset").mean().mean().idxmin()
    best = ratios[FIXED].min(axis=1)
    expanded = ratios.min(axis=1)
    gain = 1 - ratios.router
    return dict(
        pairs=len(data),
        fixed=fixed,
        fixed_relative_losses=ratios[FIXED].groupby("dataset").mean().mean().to_dict(),
        gain=interval(gain),
        gain_vs_fixed=interval(1 - ratios.router / ratios[fixed].replace(0, np.nan)),
        wins=int((gain.groupby("dataset").mean() > 0).sum()),
        harm1=int((gain < -0.01).sum()),
        harm5=int((gain < -0.05).sum()),
        zero_best=int((best == 0).sum()),
        zero_expanded=int((expanded == 0).sum()),
        fixed_regret=interval((ratios.router - best) / best.replace(0, np.nan)),
        expanded_regret=interval((ratios.router - expanded) / expanded.replace(0, np.nan)),
    )


def verified(root):
    baselines = pd.concat([read(root, t) for t in ("hybrid", "generalize")])
    routes = joined(read(root, "router"), baselines).reset_index().rename(columns={"loss": "router"})
    assert len(routes) == 850 and routes.router.notna().all()
    downstream(root, "complete")
    pilot = pd.read_json(root / "corrected-pilot.jsonl", lines=True, precise_float=True)
    pilot = pilot[pilot.method.isin(FIXED + ["augmented"])].copy()
    # The first pilot printed the GPU model once per job, before any records.
    device = "NVIDIA H100 80GB HBM3"
    log = next(root.glob("rq2-*/output/studio.log"))
    assert device in log.read_text().splitlines()
    legacy = pilot.loc[pilot.device.isna()]
    assert len(legacy) == 464
    original = read(root, "rq2")
    matches = legacy.merge(original, on=KEY + ["mask", "split", "method"], validate="one_to_one")
    assert len(matches) == len(legacy) and np.allclose(matches.loss_x, matches.loss_y)
    pilot["device"] = pilot.device.fillna(device)
    fixed = pd.concat([pilot, read(root, "expand_regular_retry")])
    table = fixed.pivot(index=KEYS, columns="method", values="loss").reset_index()
    assert len(table) == 625
    paired = routes.merge(table, on=KEYS, how="left", validate="one_to_one", suffixes=("", "_old"))
    assert np.allclose(
        paired.native_old.dropna(), paired.loc[paired.native_old.notna(), "native"], atol=1e-6, rtol=1e-5
    )
    assert paired.native_old.count() == 625
    return paired.loc[paired["shift"] != "original-original"]


def partial(root):
    # Cancelled logs have no completion manifest. Recheck against the saved snapshot.
    result = []
    for t in ("scaled", "access", "binarywide", "mixedwide", "bdraw0", "bdraw1", "bdraw2"):
        directory = next(root.glob(t + "-*"))
        info = json.loads((directory / "report.json").read_text())
        raw = (directory / "output/studio.log").read_bytes()
        assert info["status"] == "cancelled" and hashlib.sha256(raw).hexdigest() == info["sha256"]
        frames = [
            json.loads(line)
            for line in raw.splitlines()
            if line.startswith(b'{"') and b'"dataset":' in line and b'"seconds":' in line
        ]
        assert len(frames) == info["records"]
        data = pd.DataFrame(frames)
        result.append(data[data.loss.notna() & data.method.isin(FIXED[1:] + ["augmented"])])
    return pd.concat(result).pivot(index=KEYS, columns="method", values="loss").reset_index()


def main():
    root = Path("experiments/runs")
    verified_panel = verified(root)
    complete = verified_panel[verified_panel.native_old.notna()]
    assert len(complete) == 600
    print("Verified", json.dumps(audit(complete), indent=2))
    extra = partial(root)
    missing = verified_panel[verified_panel.native_old.isna()].drop(columns=FIXED[1:] + ["augmented"])
    joined_extra = missing.merge(extra, on=KEYS, how="left", validate="one_to_one")
    assert joined_extra[FIXED[1:] + ["augmented"]].notna().any(axis=1).sum() == len(
        extra[extra["shift"] != "original-original"]
    )
    all_rows = pd.concat([complete, joined_extra])
    print("All available", all_rows[FIXED + ["augmented"]].count().to_dict())
    extra_complete = all_rows.dropna(subset=FIXED + ["augmented"])
    print("Partial sensitivity", json.dumps(audit(extra_complete), indent=2))
    whole = extra_complete.groupby("dataset").filter(lambda g: len(g) == 24)
    print("Whole-task sensitivity", json.dumps(audit(whole), indent=2))


if __name__ == "__main__":
    main()
