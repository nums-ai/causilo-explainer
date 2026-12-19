"""Secondary analyses of saved adaptation curves with no new model calls."""

from collections import defaultdict

import numpy as np

if __package__:
    from .report import metrics, paired
else:
    from report import metrics, paired


def variants(row: dict) -> list:
    """Derive alternate decision rules from a saved pair of bidirectional curves."""
    curves = row["curves"]
    outputs = []
    for scope in ("common", "outside"):
        for method, key in (("M3", "gap"), ("M4", "area")):
            if any(c[scope] is None for c in curves):
                continue
            score = sum((2 * c["input"] - 1) * c[scope][key] for c in curves) / 2
            outputs.append(
                dict(row, method=method + "-" + scope, score=score, abstain=abs(score) <= 0.01)
            )
    for key in ("area", "gap"):
        gaps = [c["all"][key] for c in curves]
        losses = [c["all"]["loss"][-1] for c in curves]
        delta = np.array(gaps).reshape(2, 2) @ [-1.0, 1.0]
        relative = np.array(gaps) / np.maximum(losses, 1.0e-6)
        name = "M4" if key == "area" else "M3"
        outputs.append(
            dict(
                row,
                method=name + "-agreement",
                score=delta.mean(),
                abstain=bool(delta.prod() <= 0 or min(abs(delta)) <= 0.01),
            )
        )
        rel = float(relative.reshape(2, 2).mean(0) @ [-1.0, 1.0])
        outputs.append(dict(row, method=name + "-relative", score=rel, abstain=abs(rel) <= 0.01))
    recovery = row["recovery_delta"]["all"]
    outputs.append(dict(row, method="recovery", score=recovery, abstain=recovery == 0))
    return outputs


def diagnostic(rows: list) -> dict:
    """Keep negative controls and each violation distinct."""
    groups = defaultdict(list)
    for row in rows:
        key = row["shift"] if row["control"] or row["assumption_violation"] else "cause"
        groups[key].append(row)
        if row["method"] == "M4":
            groups[key].extend(variants(row))
    result = {}
    for key, group in groups.items():
        result[key] = {}
        for method in sorted({r["method"] for r in group}):
            subset = [r for r in group if r["method"] == method]
            result[key][method] = metrics(subset)
            if key == "cause":
                result[key][method]["vs_kci"] = paired(group, method, "MSS-KCI-soft")
    return result
