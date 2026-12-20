"""Two method families, one matched median, explicit missing legacy coverage."""

import json
from pathlib import Path

import pandas as pd

from .paired import KEY, interval, read
from .projection_report import compare


def join(base, wide):
    prior = base[base.method.isin(["observed", "median"])].copy()
    prior["method"] = prior.method.replace({"observed": "candidate"})
    prior["path"] = "projection"
    extra = wide.copy()
    extra["method"] = extra.method.replace({"bounded": "candidate"})
    extra["path"] = "bounded"
    combined = pd.concat([prior, extra], ignore_index=True)
    errors = combined.get("error", pd.Series(index=combined.index, dtype=object)).notna()
    good = combined[~errors]
    if good.duplicated(KEY + ["method"]).any():
        raise ValueError("Duplicate key")
    for c in ("mask", "split", "device"):
        if good[c].isna().any() or (good.groupby(KEY)[c].nunique() > 1).any():
            raise ValueError("Unmatched " + c)
    return good


def metrics(df):
    result = {}
    for metric in ["nrmse", "macro_f1", "accuracy"]:
        p = (
            df.pivot(index=KEY, columns="method", values=metric)
            .reindex(columns=["candidate", "median"])
            .dropna()
        )
        if p.empty:
            continue
        means = p.groupby("dataset").mean().mean()
        result[metric] = dict(
            pairs=len(p), means=means.to_dict(), delta=interval(p.candidate - p["median"])
        )
    return result


def main(root, wide=None):
    previous = pd.concat([read(root, s) for s in ("inductive", "inductive_regular", "inductive_large")])
    changes = pd.concat([read(root, s) for s in ("projsmall", "projlarge")])
    base = compare(previous, changes)
    if wide is None:
        wide = pd.concat([read(root, s) for s in ("boundedbinary", "boundedmixed")])
    scored = join(base, wide)
    both = scored.pivot(index=KEY, columns="method", values="seconds").dropna()
    result = dict(
        expected=408,
        paired=len(both),
        coverage=scored.groupby("method").size().to_dict(),
        legacy_tasks=base.dataset.nunique(),
        combined_vs_median=metrics(scored),
    )
    wide = scored[scored.path == "bounded"]
    unseen = wide[~((wide["shift"] == "mcar10") & (wide.seed == 0))]
    result["new_masks_vs_median"] = metrics(unseen)
    for name, frame in wide.groupby("dataset"):
        run = frame[frame.method == "candidate"]
        if not run.observed_preserved.eq(True).all():
            raise ValueError("Observed check absent")
        result[name] = dict(
            quality=metrics(frame),
            conditions=len(run),
            max_time=run.seconds.max(),
            median_time=run.seconds.median(),
            p95_time=run.seconds.quantile(0.95),
            mean_time=run.seconds.mean(),
            mean_model_time=run.model_seconds.mean(),
            peak_gb=run.peak.max() / 1e9,
            under_60=int((run.seconds <= 60).sum()),
            budget_exceeded=int(run.over_budget.eq(True).sum()),
            calls=run.calls.sum(),
            fallbacks=run.fallback.value_counts().to_dict(),
            per_shift={s: metrics(g) for s, g in frame.groupby("shift")},
        )
    print(json.dumps(result, indent=2, default=lambda v: v.item()))


if __name__ == "__main__":
    main(Path("experiments/runs"))
