"""Match bounded method results to available rows of a cancelled baseline."""

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

from .paired import KEY, read


def compare(root, track):
    original = root / "inductive_wide-9ad7e1235c7f4f99afb2ab382fb6f0fc"
    raw = (original / "output/studio.log").read_bytes()
    if (
        hashlib.sha256(raw).hexdigest()
        != "75cbb1604b30fe128115e6611b9f63175c6fceda9d376cd027c582d6f0b55994"
    ):
        raise ValueError("Changed partial snapshot")
    refs = pd.DataFrame(
        [json.loads(line) for line in raw.splitlines() if line.startswith(b'{"warm_seconds"')]
    )
    data = read(root, track)
    keys = KEY + ["split", "mask", "device"]
    matched = data.merge(refs, on=keys, suffixes=("", "_ref"), validate="one_to_many")
    if len(matched) != len(refs) or len(data) != 2 or "error" in data:
        raise ValueError("Expected two complete matched pilot rows")
    for row in matched.itertuples():
        for name, result in row.variants.items():
            yield dict(
                dataset=row.dataset,
                method=name,
                reference=row.method_ref,
                seconds=row.seconds,
                model_seconds=row.model_seconds,
                peak_gb=row.peak / 1e9,
                speedup=row.seconds_ref / row.seconds,
                relative_nrmse=result["nrmse"] / row.nrmse - 1
                if result["nrmse"] is not None and row.nrmse > 0
                else None,
                f1_points=100 * (result["macro_f1"] - row.macro_f1),
                **result,
            )


if __name__ == "__main__":
    for item in compare(Path("experiments/runs"), sys.argv[1]):
        print(json.dumps(item))
