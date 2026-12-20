"""Compare the frozen binary update against exactly matched prior runs."""

from pathlib import Path

import pandas as pd

from .paired import KEY, read


def compare():
    root = Path("experiments/runs")
    old = read(root, "boundedbinary").query("method=='bounded'")
    new = read(root, "reversebinary")
    projected = read(root, "projectbinary")
    keys = KEY + ["split", "mask", "device"]
    assert len(new) == 9 and new.route.eq("binary_reverse").all()
    assert len(projected) == 3 and projected.route.eq("binary_projected").all()
    combined = pd.concat([new, projected], ignore_index=True)
    assert combined.observed_preserved.all()
    pair = combined.merge(old, on=keys, validate="one_to_one", suffixes=("", "_old"))
    assert len(pair) == 12
    print(pair.groupby("shift")[["macro_f1", "macro_f1_old", "seconds"]].mean())
    print(
        "wins",
        (pair.macro_f1 > pair.macro_f1_old).sum(),
        "max seconds",
        new.seconds.max(),
        "peak",
        new.peak.max(),
    )
    for track in ("reciprocal", "propagate_retry"):
        dev = read(root, track).merge(new, on=keys, validate="one_to_one")
        assert len(dev) == 1
        print(track, dev.macro_f1.iloc[0], dev.variants.iloc[0])
    other = pair[~(pair["shift"].eq("mcar10") & pair.seed.eq(0)) & ~pair["shift"].eq("block30")]
    print("other 8", other.macro_f1.mean(), other.macro_f1_old.mean())


if __name__ == "__main__":
    compare()
