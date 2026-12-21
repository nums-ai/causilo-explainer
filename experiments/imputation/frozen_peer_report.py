"""Verify exact replay keys and compare the frozen companion on each panel."""

from pathlib import Path

import numpy as np
import pandas as pd

from .fixed_report import FIXED, KEYS, audit, verified
from .paired import KEY, interval, read, repair_empty, repair_primary


def checked(root, track):
    d = read(root, track)
    if "error" in d and d.error.notna().any():
        print(track, d[d.error.notna()].groupby("dataset").error.first())
        raise ValueError("Failed conditions cannot be replayed")
    device = d.device.dropna().unique().item()
    if device not in next(root.glob(track + "-*/output/studio.log")).read_text().splitlines():
        raise ValueError("Unverified device")
    if d.loc[d.method.ne("preserve"), "device"].isna().any():
        raise ValueError("Unknown measurement device")
    d["device"] = d.device.fillna(device)
    return d


def summarize(d):
    if (
        not d.index.is_unique
        or not np.isfinite(d[["peer", "native"]].to_numpy()).all()
        or (d.native <= 0).any()
    ):
        raise ValueError("Unpaired losses")
    g = 1 - d.peer / d.native
    print(
        len(g),
        interval(g),
        "harms",
        int((g < -0.01).sum()),
        int((g < -0.05).sum()),
        "wins",
        int((g.groupby("dataset").mean() > 0).sum()),
    )
    print("per dataset", g.groupby("dataset").mean().round(5).to_dict())


def arena(root, originals):
    data = checked(root, "frozen_peer")
    if len(data) != 650 or data.duplicated(KEY).any():
        raise ValueError("Unexpected roster")
    raw = pd.concat([read(root, t) for t in ["hybrid", "generalize"]])
    wide = raw.pivot(index=KEYS, columns="method", values=["loss", "official"])
    old = read(root, "router").set_index(KEYS)
    for k in ("native", "adaptive"):
        idx = old.replay.eq(k)
        for col in ["loss", "official"]:
            old.loc[idx, col] = wide[col, k].reindex(old.index[idx])
    if old.loss.isna().any():
        raise ValueError("Incomplete prior")
    trial = pd.concat([data, originals], ignore_index=True).set_index(KEYS)
    keep = trial.method.eq("preserve")
    if not trial.loc[keep, "replay"].eq("router").all():
        raise ValueError("Unexpected fallback")
    trial.loc[keep, ["loss", "official"]] = old.loc[trial.index[keep], ["loss", "official"]]
    print("26-task decisions", data.groupby(["method", "shift"]).size().to_dict())
    pilot = read(root, "companion_down").set_index(KEYS)
    changes = read(root, "sparse_down").dropna(subset=["variants"]).set_index(KEYS)
    assert len(pilot) == 192 and len(changes) == 48 and len(originals) == 8
    for k in ["loss", "official"]:
        pilot[k] = pilot.variants.map(lambda v: v["equal"][k])
        pilot.loc[changes.index, k] = changes.variants.map(lambda v: v["asymmetric"][k])
    final = pd.concat([trial[["loss", "official"]], pilot[["loss", "official"]]])
    if (
        len(final) != 850
        or not final.index.is_unique
        or not final.index.sort_values().equals(old.index.sort_values())
    ):
        raise ValueError("Unmatched split, mask, device or condition")
    final = final.rename(columns={"loss": "peer", "official": "official_peer"})
    final["native"] = wide["loss", "native"]
    final["router"] = old.loss
    final["official_native"] = wide["official", "native"]
    final["metric"] = raw.query("method=='native'").set_index(KEYS).metric
    if final.isna().any().any():
        raise ValueError("Missing official scores")
    original = final.index.get_level_values("shift") == "original-original"
    ext = final.index.get_level_values("dataset").isin(data.dataset)
    print("original")
    summarize(final[original])
    for label, flag in [("26", ext), ("34", np.ones(len(final), bool))]:
        d = final[flag & ~original]
        print(label)
        summarize(d)
        print("vs router in native units", interval((d.router - d.peer) / d.native))
        print(d.groupby("metric")[["official_native", "official_peer"]].mean())
    controls = verified(root).set_index(KEYS).dropna(subset=FIXED)
    controls["router"] = final.peer
    print("fixed subset", audit(controls.reset_index()))
    return final


def external(root, data):
    old = repair_primary(read(root, "external_primary"), read(root, "boolfix"))
    fixed = repair_empty(read(root, "external_fixed"), read(root, "emptyfix"))
    for k, n, base in [
        ("holdout", 125, pd.concat([old, fixed])),
        ("fresh", 85, pd.concat([read(root, "fresh"), read(root, "freshfixed")])),
    ]:
        scores = base.pivot(index=KEYS, columns="method", values="loss")
        peer = data[data.panel.eq(k)].copy()
        peer["dataset"] = peer.dataset.astype(int)
        if len(peer) != n or len(scores) != n or peer.duplicated(KEY).any():
            raise ValueError("Incomplete external panel")
        scores["peer"] = peer.set_index(KEYS).loss
        for shift, d in scores.groupby("shift"):
            print(k, shift)
            summarize(d)
            best = d[FIXED].div(d.native, axis=0).groupby("dataset").mean().mean().idxmin()
            print("best fixed", best, interval(1 - d.peer / d[best]))
            contenders = FIXED + ["peer"]
            if "qdmac_causilo" in d and d.qdmac_causilo.notna().all():
                contenders.append("qdmac_causilo")
            if d[contenders].isna().any().any():
                raise ValueError("Missing regret comparator")
            oracle = d[contenders].min(axis=1)
            print(
                "regret",
                interval(d.peer / oracle.replace(0, np.nan) - 1),
                "zero exclusions",
                int(oracle.eq(0).sum()),
            )
            if "qdmac_causilo" in d and d.qdmac_causilo.notna().all():
                print("vs aligned", interval(1 - d.peer / d.qdmac_causilo))


if __name__ == "__main__":
    root = Path("experiments/runs")
    df = checked(root, "peer_external")
    arena(root, df[df.panel.eq("arena")])
    external(root, df)
