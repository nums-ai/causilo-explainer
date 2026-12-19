"""Mask-only query adaptation. Strict training-only selection remains separate."""

import hashlib
import json

import numpy as np

from .common import ROOT, measure, record
from .policy import select
from .rq2 import PILOT, SHIFTS, evaluate, load, mask


def resample(rows, patterns, seed, calibrate):
    rng = np.random.default_rng(seed)
    sampled = patterns[rng.integers(0, len(patterns), size=len(rows))].copy()
    if calibrate:
        base = rows.isna().mean().to_numpy()
        target = patterns.mean(axis=0)
        denom = (1 - base) * target
        keep = np.divide(np.maximum(0, target - base), denom, out=np.zeros_like(target), where=denom > 0)
        sampled &= rng.random(sampled.shape) < keep
    return rows.mask(sampled)


def choose(run, x, y, missing, metric, scorer=evaluate, *, calibrate=False):
    if (
        not missing.columns.equals(x.columns)
        or missing.empty
        or missing.isna().any().any()
        or any(dtype != np.dtype(bool) for dtype in missing.dtypes)
    ):
        raise ValueError("Expected a nonempty boolean mask in training column order")
    if not missing.to_numpy().any():
        return "native", dict(selected="native", reason="complete_query", oof={})
    patterns = missing.to_numpy(copy=True)
    rates = []

    def inject(train, rows, role, seed):
        if role == "fit":
            return rows
        q = resample(rows, patterns, seed, calibrate)
        rates.append(
            dict(cells=q.size, before=int(rows.isna().sum().sum()), after=int(q.isna().sum().sum()))
        )
        return q

    best, details = select(
        run, x, y, metric, ("fit", "validation"), 42, ("native", "pr12"), scorer, inject
    )
    return best, dict(
        **details, fold_masks=rates, query_rate=float(patterns.mean()), calibrated=calibrate
    )


def pilot_mask(a, b, right, seed):
    """Replay 0964fa8 exactly, including its original odd-width block rule."""
    if right != "block30":
        return mask(a, b, right, seed)
    rng = np.random.default_rng(seed)
    return b.mask(np.outer(rng.random(len(b)) < 0.6, rng.permutation(b.shape[1]) < b.shape[1] // 2))


def main(calibrate=False):
    tasks = {
        t["dataset_name"]: t for t in json.loads((ROOT / "tabarena_manifest.json").read_text())["tasks"]
    }
    cache = {}
    for name in PILOT:
        t = tasks[name]
        try:
            a, b, y, _, sha = load(t)
            for seed in range(3):
                for left, right in SHIFTS:
                    if seed and left == right == "original":
                        continue
                    x = mask(a, a, left, seed)
                    missing = pilot_mask(a, b, right, seed + 1000).isna().reset_index(drop=True)

                    def fit(run):
                        run.cache = cache
                        return choose(run, x, y, missing, t["official_metric"], calibrate=calibrate)[1]

                    measure(
                        dict(
                            dataset=name,
                            shift=left + "-" + right,
                            seed=seed,
                            split=sha,
                            mask=hashlib.sha256(
                                x.isna().values.tobytes() + missing.values.tobytes()
                            ).hexdigest(),
                        ),
                        fit,
                    )
        except Exception as e:
            record(dataset=name, error=str(e)[:200])


if __name__ == "__main__":
    import sys

    main("--calibrate" in sys.argv)
