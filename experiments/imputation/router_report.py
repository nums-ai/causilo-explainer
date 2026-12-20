"""Join mask-only routes to the exact verified native or adaptive result."""

from pathlib import Path

import pandas as pd

from .paired import KEY, interval, read


def joined(data, prior):
    keys = KEY + ["mask", "device", "split"]
    wide = prior.pivot(index=keys, columns="method", values="loss")
    rows = data.dropna(subset=["shift", "seed"]).copy()
    out = rows.join(wide, on=keys, validate="one_to_one")
    if out[["native", "adaptive"]].isna().any().any():
        raise ValueError("Unmatched baseline")
    if "loss" not in out:
        out["loss"] = float("nan")
    if "replay" in out:
        for k in ("native", "adaptive"):
            use = out["replay"].eq(k)
            out.loc[use, "loss"] = out.loc[use, k]
    return out.set_index(KEY)


if __name__ == "__main__":
    root = Path("experiments/runs")
    base = pd.concat([read(root, t) for t in ("hybrid", "generalize")])
    df = joined(read(root, "router"), base)
    raw = df[df.index.get_level_values("shift") != "original-original"]
    gain = 1 - raw.loss / raw.native
    print("coverage", df.loss.count(), "/ 850", gain.count(), "/ 816")
    print("replayed", df.replay.value_counts().to_dict())
    print(
        interval(gain),
        int((gain < -0.01).sum()),
        int((gain < -0.05).sum()),
        int((gain.groupby("dataset").mean() > 0).sum()),
    )
    print(gain.groupby("shift").mean())
