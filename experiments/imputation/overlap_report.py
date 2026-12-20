"""Check same-output reproduction and first five warm samples per condition."""

from pathlib import Path

import numpy as np
import pandas as pd

from .paired import KEY, read


def compare(root, track="overlap"):
    data = read(root, track)
    keys = KEY + ["device", "split", "mask"]
    if len(data) != 128 or data.warm_seconds.map(len).ne(5).any():
        raise ValueError("Incomplete timing records")
    old = read(root, "targeted")
    changed = old[old.method.eq("targeted")]
    kept = read(root, "cover_down").merge(
        old[old.method.eq("preserve")][KEY + ["split", "mask"]],
        on=KEY + ["split", "mask"],
        validate="one_to_one",
    )

    def score(d, k):
        return d[keys].assign(prior=d.variants.map(lambda v: v[k]["loss"]))

    frozen = pd.concat([score(changed, "strong"), score(kept, "half")])
    native = data.query("method=='native'")
    run = data[data.method.eq(track)]
    pairs = run.merge(native, on=keys, validate="one_to_one", suffixes=("", "_native")).merge(
        frozen, on=keys, validate="one_to_one"
    )
    assert len(pairs) == 64 and pairs.seed.eq(0).all()
    control = read(root, "hybrid").query("method=='native'")
    check = native.merge(control, on=keys, validate="one_to_one")
    assert len(check) == 64 and np.allclose(check.loss_x, check.loss_y, rtol=1e-5, atol=1e-7)
    print("relative drift", (pairs.loss / pairs.prior - 1).abs().max())
    for name, sub in [("all", pairs), *pairs.groupby("paths")]:
        p, q = [
            np.quantile(sub[c].explode().astype(float), 0.95)
            for c in ["warm_seconds", "warm_seconds_native"]
        ]
        print(name, len(sub), p, q, p / q)
    print(
        pairs.groupby("paths")[
            ["rank_time", "prep_time", "wait_time", "remaining_time", "calls", "peak"]
        ]
        .median()
        .to_string()
    )
    print("peak bytes", pairs.peak.max(), "wall max model", pairs.seconds.max())
    if not np.allclose(pairs.loss, pairs.prior, atol=1e-7, rtol=1e-5):
        raise ValueError("Changed candidate")


if __name__ == "__main__":
    import sys

    compare(Path("experiments/runs"), *sys.argv[1:])
