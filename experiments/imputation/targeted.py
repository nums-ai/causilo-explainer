"""Train on resampled query masks after projecting a common missing subset."""

import numpy as np
import pandas as pd


def adjust(run, x, q, y, metric, *, tilt=0):
    from .cover_down import importance, plan
    from .specialist import predict
    from .supplement import augment

    groups = plan(x.isna(), q.isna(), importance(x, y, metric), limit=1)
    # Base plus at most two half-augmented contexts on disjoint query subsets.
    baseline = predict(run, x, q, y, metric, adapt=False)[0]
    conditional = baseline.copy()
    remainder = np.ones(len(q), bool)
    if groups:
        remainder &= ~groups[0][1]
    for cols, rows in [*groups, ([], remainder)]:
        if not rows.any():
            continue
        keep = x.columns.delete(cols) if cols else x.columns
        query = q.loc[rows, keep]
        if tilt:
            from .tilt import augment as biased

            train, labels = biased(x[keep], y, query.isna(), tilt)
        else:
            train, labels = augment(x[keep], y, query.isna(), half=True)
        conditional[rows] = predict(run, train, query, labels, metric, adapt=False)[0]
    return baseline, conditional, int((~remainder).sum())


def compare(root, track="targeted"):
    from .fixed_report import audit, verified
    from .paired import KEY, interval, read

    keys = KEY + ["split", "mask", "device"]
    ref = (
        read(root, "hybrid")
        .query("method=='native'")[keys + ["loss", "warm_seconds"]]
        .rename(columns={"warm_seconds": "native_warm"})
    )
    cover = read(root, "cover_down")
    d = read(root, track)
    preserved = d.method.eq("preserve")
    assert preserved.sum() == 144 and d.loc[preserved, "replay"].eq("cover_half").all()
    assert d.loc[~preserved, "device"].notna().all() and d.device.nunique() == 1
    # A replay marker has no new device timing. Verify both jobs used this GPU model.
    device = d.device.dropna().iloc[0]
    assert device in next(root.glob(track + "-*/output/studio.log")).read_text().splitlines()
    d.loc[preserved, "device"] = device
    scores = ref.merge(cover[keys + ["variants", "warm_seconds"]], on=keys, validate="one_to_one")
    pairs = scores.merge(d, on=keys, validate="one_to_one", suffixes=("_cover", "")).set_index(KEY)
    assert len(pairs) == 192
    keep = pairs.method.eq("preserve")
    assert pairs.loc[~keep, "variants"].notna().all()
    results = pd.DataFrame(
        {k: pairs.variants_cover.map(lambda v: v[k]["loss"]) for k in ["router", "half"]}
    )
    for method in ("equal", "strong", "full"):
        values = results.half.copy()
        values[~keep] = pairs.loc[~keep, "variants"].map(lambda v: v[method]["loss"])
        results[method] = values
    gain = 1 - results.div(pairs.loss, axis=0)
    print("reused", keep.sum(), "calls", pairs.calls.value_counts())
    measured = pairs.warm_seconds.str[0].where(~keep, pairs.warm_seconds_cover.str[0])
    warm = pairs.index.get_level_values("seed") == 0
    assert measured.notna().eq(warm).all()
    for sample in (warm & ~keep, warm):
        native = pairs.native_warm[sample].str[0].quantile(0.95)
        actual = measured[sample].quantile(0.95)
        print("first warm", sample.sum(), actual, native, actual / native)
    controls = verified(root).set_index(KEY).loc[pairs.index].copy()
    for k in ["mask", "device", "split"]:
        assert (controls[k] == pairs[k]).all()
    for k in ["half", "strong", "equal"]:
        table = controls.copy()
        table["router"] = results[k]
        stats = audit(table.reset_index())
        print(k, stats["fixed"], stats["expanded_regret"], stats["zero_expanded"])
    print(gain.groupby("shift").mean())
    for k in gain:
        print(
            k,
            interval(gain[k]),
            (gain[k] < -0.01).sum(),
            (gain[k] < -0.05).sum(),
            (gain[k].groupby("dataset").mean() > 0).sum(),
        )


def pair(run, x, q, y, metric):
    """Two contexts, using lighter masking for the full-feature model."""
    from .cover_down import importance, plan
    from .specialist import predict
    from .supplement import augment

    groups = plan(x.isna(), q.isna(), importance(x, y, metric), limit=1)
    a, u = augment(x, y, q.isna(), half=True)
    # Keep a quarter of the augmented half alongside every original row.
    extra = len(a) - len(x)
    positions = np.r_[
        np.arange(len(x)), len(x) + np.random.default_rng(42).choice(extra, extra // 4, replace=False)
    ]
    first = predict(run, a.iloc[positions], q, u.iloc[positions], metric, adapt=False)[0]
    other = first.copy()
    if not groups:
        return first, other, 0
    cols, rows = groups[0]
    keep = x.columns.delete(cols)
    query = q.loc[rows, keep]
    a, u = augment(x[keep], y, query.isna(), half=True)
    other[rows] = predict(run, a, query, u, metric, adapt=False)[0]
    return first, other, int(rows.sum())


if __name__ == "__main__":
    import sys
    from pathlib import Path

    compare(Path("experiments/runs"), *sys.argv[1:])
