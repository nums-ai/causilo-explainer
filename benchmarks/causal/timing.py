"""Validate matched pair measurements and summarize the two timing scopes."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

if __package__:
    from .external import subset, weighted
else:
    from external import subset, weighted


def summary(folder: Path, source: Path, single: bool) -> dict:
    """Check every timed ID, then bootstrap groups with paired scores and times."""
    rows = [json.loads(x) for x in (folder / "timing.jsonl").read_text().splitlines()]
    original = [json.loads(x) for x in (source / "pairs.jsonl").read_text().splitlines()]
    expected = [(r["group"], r["pid"]) for r in original]
    if single:
        expected = list(subset(expected))
    if expected != [(r["group"], r["pid"]) for r in rows] or len(set(expected)) != (
        190 if single else 2899
    ):
        raise ValueError("Mismatched pair order or identity")
    groups = defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r)
    if len(groups) != 19 or (single and any(len(v) != 10 for v in groups.values())):
        raise ValueError("Unbalanced group manifest")
    sample = np.random.default_rng(115).integers(0, 19, (5000, 19))
    scores = []
    elapsed = []
    out = {"pairs": len(rows)}
    for key, expected_members in (("causilo", 1), ("reference", 1 if single else 8)):
        counts = {r[key].get("members") for r in rows}
        if counts != {expected_members} and (single or counts != {None}):
            raise ValueError(f"Unexpected {key} counts {counts}")
        stats = [weighted([dict(r, score=r[key]["score"]) for r in group]) for group in groups.values()]
        scores.append(np.array([x["accuracy"] for x in stats]))
        elapsed.append(np.array([sum(r[key]["seconds"] for r in group) for group in groups.values()]))
        times = np.array([r[key]["seconds"] for r in rows])
        if not np.isfinite(times).all() or times.min() <= 0:
            raise ValueError("Missing time")
        out[key] = dict(
            accuracy=scores[-1].mean(),
            audrc=np.mean([x["audrc"] for x in stats]),
            total=times.sum(),
            cold=times[0],
            warm=np.percentile(times[1:], [50, 95]).tolist(),
            verified_members=next(iter(counts)),
        )
    out.update(
        delta=(scores[0] - scores[1]).mean(),
        delta_ci=np.percentile((scores[0] - scores[1])[sample].mean(1), [2.5, 97.5]).tolist(),
        speedup=elapsed[1].sum() / elapsed[0].sum(),
        speedup_ci=np.percentile(
            elapsed[1][sample].sum(1) / elapsed[0][sample].sum(1), [2.5, 97.5]
        ).tolist(),
    )
    return out
