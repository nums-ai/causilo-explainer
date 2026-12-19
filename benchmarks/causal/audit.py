"""Reconstruct the public bivariate manifest and recompute weighted metrics independently."""

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


BINARY_IDS = {"47", "70", "107"}


def check_tuebingen(univariate: set[str], observed: set[str]) -> set[str]:
    """Enforce the binary exclusions at skewd 312632b8 independently of scores."""
    expected = univariate - BINARY_IDS
    if not BINARY_IDS.issubset(univariate) or len(expected) != 99 or observed != expected:
        raise ValueError("Unexpected Tuebingen IDs")
    return expected


def expected_ids() -> dict:
    ids = {}
    for name in ("SIM", "SIMc", "SIMG", "SIMln", "Cha", "Multi", "Net"):
        count = 300 if name in ("Cha", "Multi", "Net") else 100
        ids[name] = {str(i) for i in range(1, count + 1)}
    for folder in ("AN", "AN-s", "LS", "LS-s", "MN-U"):
        ids[folder.replace("-", "")] = {f"{folder}/{i}" for i in range(1, 101)}
    for name in ("ANs", "LSs"):
        for level in ("med", "strong", "extreme"):
            ids[name + "-" + level[:3]] = {
                f"pure_{name}_{family}_{level}/{i}"
                for family in ("SN", "AGN")
                if family != "SN" or level != "extreme"
                for i in range(1, 101)
            }
    return ids


def audit(root: Path, metadata: Path) -> dict:
    record = json.loads((root / "EXT.json").read_text())["benchmark"]
    agg = defaultdict(dict)
    for line in (root / "pairs.jsonl").read_text().splitlines():
        r = json.loads(line)
        g, i = r["group"], r["pid"]
        if i in agg[g] or not math.isfinite(r["score"]) or r["truth"] not in (-1, 1):
            raise ValueError((g, i))
        agg[g][i] = r
    ids = expected_ids()
    weights = {}
    for pid, a, b, c, d, w in np.loadtxt(metadata):
        key = str(int(pid))
        if a == b and c == d:
            weights[key] = w
            if key in agg["Tuebingen"]:
                r = agg["Tuebingen"][key]
                if r["weight"] != w or r["truth"] != (1 if a < c else -1):
                    raise ValueError(key)
    excluded = BINARY_IDS
    ids["Tuebingen"] = check_tuebingen(set(weights), set(agg["Tuebingen"]))
    if len(ids["Tuebingen"]) != 99 or {k: set(v) for k, v in agg.items()} != ids:
        raise ValueError((excluded, {k: len(v) for k, v in agg.items()}))
    out = {}
    for group, items in agg.items():
        total = correct = 0.0
        curve = []
        for r in sorted(items.values(), key=lambda r: -abs(r["score"])):
            w = weights[r["pid"]] if group == "Tuebingen" else 1.0
            total += w
            correct += w * (0.5 if r["score"] == 0 else int(r["score"] * r["truth"] > 0))
            curve.append(correct / total)
        out[group] = (curve[-1], math.fsum(curve) / len(curve))
        for v, k in zip(out[group], ("accuracy", "audrc"), strict=True):
            if not math.isclose(v, record["groups"][group][k], abs_tol=1e-12):
                raise ValueError(group)
    macro = np.mean(list(out.values()), axis=0)
    np.testing.assert_allclose(
        macro, [record["macro"]["accuracy"], record["macro"]["audrc"]], atol=1e-12, rtol=0
    )
    return dict(
        groups=len(out),
        pairs=sum(map(len, agg.values())),
        excluded=sorted(excluded),
        macro=macro.tolist(),
    )
