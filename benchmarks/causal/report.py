"""Summarize a complete A or B record with paired SCM bootstrap intervals."""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def metrics(rows: list) -> dict:
    valid = [r for r in rows if "error" not in r]
    result = dict(total=len(rows), failures=len(rows) - len(valid))
    if not valid:
        return result
    scores = np.array([r["score"] for r in valid])
    correct = (1 + np.sign(scores) * [r["truth"] for r in valid]) / 2
    decided = np.array([not r["abstain"] for r in valid])
    # Average tied confidence blocks before computing prefix accuracies.
    confidence = np.abs(scores)
    ranked = np.array([correct[confidence == v].mean() for v in sorted(confidence, reverse=True)])
    precision = ranked.cumsum() / np.arange(1, len(ranked) + 1)
    result.update(
        accuracy=correct.mean(),
        audrc=precision.mean(),
        accuracy_half=precision[(len(ranked) - 1) // 2],
        coverage=decided.mean(),
        wrong_per_case=((correct == 0) & decided).mean(),
        risk=1 - correct[decided].mean() if decided.any() else None,
    )
    if "swap_score" in valid[0]:
        result["swap_consistency"] = np.mean(
            [
                np.sign(r["score"]) == -np.sign(r["swap_score"]) and r["abstain"] == r["swap_abstain"]
                for r in valid
            ]
        )
    return result


def paired(rows: list, first: str, second: str) -> dict:
    units = defaultdict(dict)
    for r in rows:
        if "error" not in r:
            units[r["mechanism"], r["seed"], r.get("shift")][r["method"]] = r
    deltas = defaultdict(list)
    for (mechanism, seed, _), pair in units.items():
        if first in pair and second in pair:
            deltas[mechanism, seed].append(
                (np.sign(pair[first]["score"]) - np.sign(pair[second]["score"]))
                * pair[first]["truth"]
                / 2
            )
    d = np.array([np.mean(x) for x in deltas.values()])
    result = dict(units=len(d), paired_cases=sum(map(len, deltas.values())))
    if len(d):
        result["delta"] = d.mean()
    if len(d) >= 10:
        result["ci95"] = np.percentile(
            np.random.default_rng(812).choice(d, (5000, len(d))).mean(axis=1), [2.5, 97.5]
        ).tolist()
    return result


def gated(rows: list) -> list:
    """Pilot-motivated M2 ablation using M1's unique rejection as a gate."""
    m1 = {(r["mechanism"], r["n"], r["seed"]): r for r in rows if r["method"] == "M1"}
    extra = []
    for r in rows:
        if r["method"] != "M2":
            continue
        other = m1[r["mechanism"], r["n"], r["seed"]]
        result = dict(r, method="M2-gated")
        for prefix in ("", "swap_"):
            result[prefix + "abstain"] = bool(
                r[prefix + "abstain"]
                or other[prefix + "abstain"]
                or r[prefix + "score"] * other[prefix + "score"] <= 0
            )
        extra.append(result)
    return rows + extra


def summarize(data: dict) -> dict:
    calls = data["calls"]
    warm = [c["seconds"] for c in calls[1:]]
    result = dict(
        first_s=calls[0]["seconds"],
        warm_p50_p95_s=np.percentile(warm, [50, 95]).tolist(),
        cuda_elapsed_s=sum(c["cuda_elapsed_ms"] for c in calls) / 1000,
        peak_bytes=max(c["peak_bytes"] for c in calls),
        calls=sum(c["predict_calls"] for c in calls),
        failed_fraction=np.mean([c["failed"] for c in calls]),
    )
    if data["stage"] == "J1":
        return dict(result, throughput=data["throughput"])
    groups = defaultdict(list)
    for row in gated(data["rows"]) if data["stage"] == "A" else data["rows"]:
        if row["control"]:
            group = "control"
        elif row.get("assumption_violation"):
            group = "violation-" + row["shift"]
        else:
            group = "primary"
        groups[f"{row['n']}/{group}"].append(row)
        if "shift" in row:
            groups[f"{row['n']}/shift-{row['shift']}"].append(row)
    comparisons = (
        [("M1", "M0"), ("M2", "M1")]
        if data["stage"] == "A"
        else [("M4", "MSS-KCI-soft"), ("M4", "M3"), ("M3", "MSS-KCI-soft")]
    )
    for key, rows in groups.items():
        result[key] = {
            m: metrics([r for r in rows if r["method"] == m])
            for m in sorted({r["method"] for r in rows})
        }
        if key.endswith("/primary"):
            result[key]["paired"] = {f"{a} vs {b}": paired(rows, a, b) for a, b in comparisons}
    return result


def join(model: dict, baseline: dict) -> dict:
    """Require all 350 matched cases and reject duplicate method rows."""
    if (
        (model["stage"], baseline["stage"]) != ("B", "MSS")
        or model["mode"] != "full"
        or baseline["mode"] != "full"
    ):
        raise ValueError("Expected full B and MSS records")

    def index(data, methods):
        cases = defaultdict(dict)
        for r in data["rows"]:
            group = cases[r["mechanism"], r["shift"], r["n"], r["seed"]]
            if r["method"] in group:
                raise ValueError("Duplicate result")
            group[r["method"]] = r["truth"]
        if len(cases) != 350 or any(
            set(g) != methods or len(set(g.values())) != 1 for g in cases.values()
        ):
            raise ValueError("Incomplete or inconsistent grid")
        return {k: next(iter(g.values())) for k, g in cases.items()}

    if index(model, {"M3", "M4"}) != index(
        baseline, {f"MSS-{test}-{mode}" for test in ("FisherZ", "KCI") for mode in ("hard", "soft")}
    ):
        raise ValueError("Unmatched cases")
    return dict(model, rows=model["rows"] + baseline["rows"])


if __name__ == "__main__":
    runs = []
    for path in sys.argv[1:]:
        record = json.loads(Path(path).read_text())
        if record["status"] != "ok":
            raise SystemExit(f"Failed record {path}")
        runs.append(record["benchmark"])
    for run in runs:
        if run["stage"] == "MSS":
            continue
        if run["stage"] == "B" and run["mode"] == "full":
            (baseline,) = [r for r in runs if r["stage"] == "MSS" and r["budget"] == run["budget"]]
            run = join(run, baseline)
        print(json.dumps(summarize(run), indent=2, allow_nan=False))
