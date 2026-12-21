"""Retrospective diagnostics only. Never expose the winner to a predictor."""

from pathlib import Path

import pandas as pd

from .paired import KEY, read
from .router_report import joined


def openml(root, extended=False, latest=False, widths=False):
    keys = KEY + ["device", "table", "mask"]
    extra = []
    if widths:
        ledger = Path(__file__).with_name("receipts.tsv").read_text().splitlines()
        for line in ledger:
            t, job, _ = line.split()
            if (
                15207 < int(job) <= 15775
                and (t.endswith("_open") or t == "local_open_retry")
                and t != "local_open"
            ):
                extra.append(t)
    direct = read(root, "fast")
    rows = [direct[keys + ["method", "nrmse", "accuracy"]]]
    for t in (
        *extra,
        "calibration",
        "ablation",
        "features",
        "links",
        "peerfix",
        "latent_open",
        "residual_open",
        "repeated_open",
        "subgroup_open",
        *(
            ("contrast_open", "repetition_open", "support_open", "hierarchy_open", "tails_open")
            if extended
            else ()
        ),
        *(
            ("evidence_open", "disjoint_open", "geometry_open", "companion_open", "guard_open")
            if latest
            else ()
        ),
    ):
        d = read(root, t)
        for k in d.variants.iloc[0]:
            values = d[keys].copy()
            values["method"] = f"{t}.{k}"
            for m in ("nrmse", "accuracy"):
                values[m] = d.variants.map(lambda v: v[k][m])
            rows.append(values)
    scores = pd.concat(rows, ignore_index=True)
    for metric, operation, count in [("nrmse", "min", 90), ("accuracy", "max", 63)]:
        p = scores.pivot(index=keys, columns="method", values=metric).dropna(how="all")
        if len(p) != count or p.isna().any().any() or p.index.droplevel(keys[3:]).has_duplicates:
            raise ValueError("Incomplete matching")
        print(metric, p.shape)
        case = p.agg(operation, axis=1).groupby("shift").mean()
        table = p.groupby(["dataset", "shift"]).mean().agg(operation, axis=1).groupby("shift").mean()
        fixed = p.groupby("shift").mean().agg(operation, axis=1)
        print(pd.DataFrame(dict(fixed=fixed, by_table=table, by_case=case)))


def downstream(root, extended=False, latest=False):
    ref = read(root, "hybrid")
    router = read(root, "router")
    p = joined(router[router.dataset.isin(ref.dataset)], ref).reset_index()
    keys = KEY + ["device", "split", "mask"]
    arms = ["native", "loss"]
    for t in (
        "latent_down",
        "residual_down",
        "donor_down",
        "bag_down",
        "subgroup_down",
        *(("contrast_down_retry", "cover_down") if extended else ()),
        *(
            ("evidence_down", "disjoint_down", "geometry_down", "companion_down", "dual_down")
            if latest
            else ()
        ),
    ):
        d = read(root, t)
        v = d[keys].copy()
        for k in d.variants.iloc[0]:
            name = f"{t}.{k}"
            v[name] = d.variants.map(lambda item: item[k]["loss"])
            if k != "router":
                arms.append(name)
        p = p.merge(v, on=keys, validate="one_to_one")
        assert len(p) == 192
        if t != "dual_down":
            assert (p[t + ".router"] / p.loss - 1).abs().max() < 1e-5
    if extended:
        for t in ("targeted", "pair", "tilt", "reverse"):
            d = read(root, t)
            kept = d.method.eq("preserve")
            assert kept.sum() == 144 and d.loc[kept, "replay"].eq("cover_half").all()
            d.loc[kept, "device"] = d.device.dropna().unique().item()
            v = d[keys].copy()
            for k in ("equal", "strong", "full"):
                name = f"{t}.{k}"
                v.loc[~kept, name] = d.loc[~kept, "variants"].map(lambda u: u[k]["loss"])
                arms.append(name)
            v["replayed"] = kept
            p = p.merge(v, on=keys, validate="one_to_one")
            assert len(p) == 192
            idx = p.pop("replayed")
            for name in arms[-3:]:
                p.loc[idx, name] = p.loc[idx, "cover_down.half"]
    relative = 1 - p.set_index(KEY)[arms].div(p.set_index(KEY).native, axis=0)
    assert not relative.isna().any().any()
    relative["oracle"] = relative.max(axis=1)
    print("RQ2", len(arms), relative.groupby("shift")[["loss", "oracle"]].mean())
    print(relative.groupby("dataset").mean().mean().sort_values(ascending=False))


def calendar_bounds(root):
    """Compare deployable development paths before any post-hoc selection."""
    from contextlib import redirect_stdout
    from io import StringIO

    from .fixed_report import KEYS
    from .frozen_peer_report import arena, checked
    from .pooled_report import evaluate

    with redirect_stdout(StringIO()):
        data = evaluate(root, matches=True)["strict"]
        initial = arena(root, checked(root, "peer_external").query("panel=='arena'"))
    losses = data[["native", "router", "peer"]].copy()
    losses["initial"] = initial.peer
    changed = checked(root, "calendar_peer").dropna(subset=["variants"]).set_index(KEYS)
    for key, base in [("calendar", "peer"), ("native_calendar", "native")]:
        losses[key] = losses[base]
        losses.loc[changed.index, key] = changed.variants.map(lambda v: v[key]["loss"])
    raw = pd.concat([read(root, t) for t in ("hybrid", "generalize")])
    losses["adaptive"] = raw.query("method=='adaptive'").set_index(KEYS).loss
    for t, pilot, arms in [
        ("frozen_block", "blockpeer_down", ["original", "equal", "replace"]),
        ("frozen_special", "specialized_down", ["control", "specialized"]),
    ]:
        measured = (
            pd.concat([checked(root, t), read(root, pilot)]).dropna(subset=["variants"]).set_index(KEYS)
        )
        if not measured.index.is_unique or len(measured.index.difference(data.index)):
            raise ValueError("Unexpected variant coverage")
        for arm in arms:
            name = t + "." + arm
            losses[name] = losses.calendar
            ix = measured.index.difference(changed.index)
            losses.loc[ix, name] = measured.loc[ix, "variants"].map(lambda v: v[arm]["loss"])
    if len(losses) != 816 or losses.isna().any().any() or not losses.gt(0).all().all():
        raise ValueError("Unmatched conditions")
    gains = 1 - losses.div(losses.native, axis=0)
    print("fixed", gains.mean().sort_values(ascending=False))
    print("oracle by dataset", gains.groupby("dataset").mean().max(axis=1).mean())
    print("oracle by dataset and shift", gains.groupby(["dataset", "shift"]).mean().max(axis=1).mean())
    gains["oracle"] = gains.max(axis=1)
    print("oracle by mask", gains.oracle.mean())
    gains["room"] = gains.oracle - gains.calendar
    print(gains.groupby("shift")[["calendar", "oracle", "room"]].mean())
    print("largest gaps", gains.groupby("dataset").room.mean().nlargest(6))


if __name__ == "__main__":
    root = Path("experiments/runs")
    import sys

    if "--calendar" in sys.argv:
        calendar_bounds(root)
        sys.exit(0)
    if "--through-widths" in sys.argv:
        openml(root, True, True, True)
        sys.exit(0)
    latest = "--latest" in sys.argv
    openml(root, "--extended" in sys.argv or latest, latest)
    downstream(root, "--extended" in sys.argv or latest, latest)
