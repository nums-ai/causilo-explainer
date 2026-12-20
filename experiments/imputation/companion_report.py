"""Reconstruct whole-case policies from mask-only route flags and verified scores."""

from pathlib import Path

import numpy as np

from .fixed_report import KEYS, audit, verified
from .paired import KEY, interval, read


def reconstruction(root):
    d = (
        read(root, "companion_open")
        .merge(read(root, "evidence_open"), on=KEY + ["device", "table", "mask"], validate="one_to_one")
        .set_index(KEY)
    )
    if len(d) != 90:
        raise ValueError("OpenML coverage")
    for k in ["nrmse", "accuracy"]:
        for arm in ["light", "equal"]:
            delta = d.variants_x.map(lambda v: v[arm][k]) - d.variants_y.map(lambda v: v["control"][k])
            if delta.count() != (90 if k == "nrmse" else 63):
                raise ValueError("Missing metric")
            print(k, arm, interval(delta))


def compare(root):
    peer = read(root, "companion_down").set_index(KEYS)
    control = verified(root).set_index(KEYS).loc[peer.index]
    warm = peer.index.get_level_values("seed") == 0
    if len(peer) != 192 or not peer.index.is_unique or peer.active.sum() != 99:
        raise ValueError("Missing pilot outcomes")
    if not np.allclose(control.router, peer.variants.map(lambda v: v["router"]["loss"]), rtol=1e-5):
        raise ValueError("Base policy mismatch")
    native = read(root, "hybrid").query("method=='native'").set_index(KEYS).loc[peer.index]
    benchmark = native.warm_seconds.str[0][warm]
    if benchmark.count() != 64:
        raise ValueError("Missing warm reference")
    print("native, companion", benchmark.quantile(0.95), peer.warm_seconds.str[0][warm].quantile(0.95))
    for t in ["targeted", "tilt", "reverse"]:
        d = read(root, t)
        retained = d.method.eq("preserve")
        if retained.sum() != 144 or not d.loc[retained, "replay"].eq("cover_half").all():
            raise ValueError("Incomplete route flags")
        device = d.device.dropna().unique().item()
        if device not in next(root.glob(t + "-*/output/studio.log")).read_text().splitlines():
            raise ValueError("Missing device")
        d.loc[retained, "device"] = device
        d = d.set_index(KEYS).loc[peer.index]
        changed = d.method.eq("targeted")
        if (changed & peer.active).any() or changed.sum() != 48:
            raise ValueError("Overlapping routes")
        for k in ("light", "equal"):
            table = control.copy()
            table["router"] = peer.variants.map(lambda v: v[k]["loss"])
            table.loc[changed, "router"] = d.loc[changed, "variants"].map(lambda v: v["strong"]["loss"])
            stats = audit(table.reset_index())
            samples = peer.warm_seconds.str[0].where(~changed, d.warm_seconds.str[0])[warm]
            if samples.count() != 64:
                raise ValueError("Incomplete timing")
            print(
                t,
                k,
                stats["gain"],
                stats["fixed"],
                stats["harm1"],
                stats["harm5"],
                stats["wins"],
                stats["expanded_regret"]["mean"],
                stats["zero_expanded"],
                samples.quantile(0.95) / benchmark.quantile(0.95),
            )


def cost(root, track):
    d = read(root, track)
    if len(d) != 192 or d.duplicated(KEY).any():
        raise ValueError("Missing pilot conditions")
    if track == "sparse_down":
        preserved = d.replay.eq("companion_equal")
        if preserved.sum() != 144 or not d.loc[~preserved, "action"].eq("half").all():
            raise ValueError("Incomplete route flags")
        device = d.device.dropna().unique().item()
        if device not in next(root.glob(track + "-*/output/studio.log")).read_text().splitlines():
            raise ValueError("Missing device")
        d.loc[preserved, "device"] = device
    d = d.set_index(KEYS)
    controls = verified(root).set_index(KEYS).loc[d.index]
    warm = d.index.get_level_values("seed") == 0
    native = read(root, "hybrid").query("method=='native'").set_index(KEYS).loc[d.index]
    measured = d.variants.notna()
    if track == "sparse_down":
        if measured.sum() != 48 or d.loc[measured, "replay"].notna().any():
            raise ValueError("Invalid replay")
        peer = read(root, "companion_down").set_index(KEYS).loc[d.index]
        if peer.loc[measured, "active"].any():
            raise ValueError("Overlapping policy flags")
        d.loc[~measured, "warm_seconds"] = peer.loc[~measured, "warm_seconds"]
    elif not measured.all():
        raise ValueError("Incomplete run")
    trial = d.warm_seconds.str[0][warm]
    reference = native.warm_seconds.str[0][warm]
    if trial.count() != 64 or reference.count() != 64:
        raise ValueError("Warm samples")
    print(
        track,
        d.calls.value_counts().to_dict(),
        trial.quantile(0.95),
        reference.quantile(0.95),
        trial.quantile(0.95) / reference.quantile(0.95),
    )
    for k in ["light", "equal", "asymmetric", "peer"]:
        table = controls.copy()
        table.loc[measured, "router"] = d.loc[measured, "variants"].map(lambda v: v[k]["loss"])
        if track == "sparse_down":
            table.loc[~measured, "router"] = peer.loc[~measured, "variants"].map(
                lambda v: v["equal"]["loss"]
            )
        stats = audit(table.reset_index())
        print(
            k,
            stats["gain"],
            stats["fixed"],
            stats["harm1"],
            stats["harm5"],
            stats["wins"],
            stats["expanded_regret"]["mean"],
            stats["zero_expanded"],
        )


if __name__ == "__main__":
    r = Path("experiments/runs")
    reconstruction(r)
    compare(r)
    for t in ["dual_down", "sparse_down"]:
        if list(r.glob(t + "-*/report.json")):
            cost(r, t)
