"""Recompute actual OOF missing fractions without fitting any models."""

import json

from .batch_policy import PILOT, ROOT, SHIFTS, choose, load, mask, pilot_mask, record


def main():
    tasks = {
        t["dataset_name"]: t for t in json.loads((ROOT / "tabarena_manifest.json").read_text())["tasks"]
    }
    for name in PILOT:
        t = tasks[name]
        a, b, y, _, sha = load(t)
        for seed in range(3):
            for left, right in SHIFTS:
                if seed and left == right == "original":
                    continue
                x = mask(a, a, left, seed)
                missing = pilot_mask(a, b, right, seed + 1000).isna()
                for adjust in [False, True]:
                    _, info = choose(
                        None,
                        x,
                        y,
                        missing,
                        t["official_metric"],
                        lambda *args: dict(loss=1.0),
                        calibrate=adjust,
                    )
                    rates = info.get("fold_masks", [])
                    record(
                        dataset=name,
                        shift=left + "-" + right,
                        seed=seed,
                        split=sha,
                        calibrated=adjust,
                        train=x.isna().values.mean(),
                        query=missing.values.mean(),
                        actual=sum(r["after"] for r in rates) / x.size if rates else None,
                    )


if __name__ == "__main__":
    main()
