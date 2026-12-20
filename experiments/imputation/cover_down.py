"""Allocate at most two extra projection contexts by covered missing signal."""

import hashlib
import itertools
import json
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from .common import ROOT, measure, record
from .contrasts import audit
from .latent_down import reference
from .rq2 import EXTRA, PILOT, SHIFTS, load, loss_metrics, mask
from .shortcut import route
from .specialist import predict


def importance(x, y, metric):
    from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor

    rows = np.random.default_rng(42).choice(len(x), min(4096, len(x)), replace=False)
    a = x.iloc[rows]
    design = np.column_stack(
        [
            a[c].to_numpy(float) if pd.api.types.is_numeric_dtype(a[c]) else pd.factorize(a[c])[0]
            for c in a
        ]
    )
    model = ExtraTreesRegressor if metric == "rmse" else ExtraTreesClassifier
    return (
        model(n_estimators=16, max_depth=6, random_state=42)
        .fit(np.nan_to_num(design, nan=-1), y.iloc[rows])
        .feature_importances_
    )


def plan(train_mask, query_mask, weights, limit=2):
    """Greedily cover loss of informative inputs without removing a visible value."""
    if len(weights) < 2:
        return []
    gaps = query_mask.to_numpy()
    signal = weights * (1 - train_mask.mean().to_numpy())
    top = np.argsort(-signal)[:8]
    options = []
    for n in range(1, min(4, len(weights))):
        for columns in itertools.combinations(top, n):
            affected = gaps[:, columns].all(1)
            if affected.mean() < 0.05:
                continue
            utility = signal[list(columns)].sum() * affected
            options.append((columns, utility))
    if not options:
        return []
    gains = np.stack([u for _, u in options])
    covered = np.zeros(len(gaps))
    selected = []
    for _ in range(limit):
        improvement = np.maximum(0, gains - covered).mean(1)
        k = improvement.argmax()
        if improvement[k] < 0.005:
            break
        selected.append(k)
        covered = np.maximum(covered, gains[k])
    if not selected:
        return []
    owner = gains[selected].argmax(axis=0)
    return [(list(options[k][0]), (owner == i) & (covered > 0)) for i, k in enumerate(selected)]


def estimate(run, x, q, y, metric, geometry=False):
    ref = reference(run, x, q, y, metric)
    if route(x.isna(), q.isna())[0] == "project" or x.shape[1] > 128:
        return ref, ref, 0
    groups = plan(x.isna(), q.isna(), importance(x, y, metric))
    out = ref.copy()
    total = 0
    for cols, rows in groups:
        if not rows.any():
            continue
        kept = x.columns.delete(cols)
        a, b = x[kept], q.loc[rows, kept]
        if geometry:
            from .geometry import transform

            a, b = transform(a, b)
        out[rows] = predict(run, a, b, y, metric, adapt=False)[0]
        total += int(rows.sum())
    return ref, out, total


def case(t, targeted=False, geometry=False):
    a, b, y, v, sha = load(t)
    cache = {}
    start = time.monotonic()
    for seed in range(3):
        for left, right in SHIFTS + EXTRA:
            if left == right == "original":
                continue
            x = mask(a, a, left, seed)
            q = mask(a, b, right, seed + 1000)
            meta = dict(
                dataset=t["dataset_name"],
                shift=left + "-" + right,
                seed=seed,
                split=sha,
                method="geometry" if geometry else "targeted" if targeted else "cover",
                mask=hashlib.sha256(x.isna().values.tobytes() + q.isna().values.tobytes()).hexdigest(),
            )
            if targeted and route(x.isna(), q.isna())[0] != "half":
                record(**{**meta, "method": "preserve"}, replay="cover_half")
                continue
            if time.monotonic() - start > 250:
                record(**meta, error="budget")
                continue

            def score(run):
                run.cache = cache
                metric = t["official_metric"]
                if targeted:
                    from .targeted import adjust, pair

                    estimator = pair if targeted == "pair" else adjust
                    details = {}
                    kwargs = {}
                    if targeted in ("tilt", "reverse"):
                        from .tilt import alignment

                        signal = alignment(x, q.isna())
                        strength = min(1.0, max(0.0, (signal - 1) / 2)) * (
                            3 if targeted == "tilt" else -3
                        )
                        kwargs["tilt"] = strength
                        details.update(alignment=signal, strength=strength)
                    base, conditional, total = estimator(run, x, q, y, metric, **kwargs)
                    variants = {
                        k: loss_metrics((1 - w) * base + w * conditional, v, y, metric)
                        for k, w in [("equal", 0.5), ("strong", 0.8), ("full", 1)]
                    }
                    return dict(variants=variants, projected=total, **details)
                ref, p, total = estimate(run, x, q, y, metric, geometry)
                results = {
                    k: loss_metrics((1 - w) * ref + w * p, v, y, metric)
                    for k, w in [("router", 0), ("light", 0.25), ("half", 0.5), ("project", 1)]
                }
                return dict(variants=results, projected=total, buckets=audit(ref, p, y, v, q, metric))

            measure(meta, score, repeats=int(seed == 0))


if __name__ == "__main__":
    tasks = [
        t
        for t in json.loads((ROOT / "tabarena_manifest.json").read_text())["tasks"]
        if t["eligible"] and t["dataset_name"] in PILOT
    ]
    targeted = next((k for k in ("pair", "tilt", "reverse", "targeted") if "--" + k in sys.argv), False)
    if targeted:
        sys.argv.remove("--" + targeted)
    geometry = "--geometry" in sys.argv
    if geometry:
        sys.argv.remove("--geometry")
    if len(sys.argv) > 1:
        case(tasks[int(sys.argv[1])], targeted, geometry)
    else:
        for i, t in enumerate(tasks):
            try:
                subprocess.run(
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "experiments.imputation.cover_down",
                        str(i),
                        *(["--geometry"] if geometry else []),
                        *(["--" + targeted] if targeted else []),
                    ],
                    check=True,
                    timeout=290,
                )
            except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
                record(
                    dataset=t["dataset_name"],
                    method="geometry" if geometry else "targeted" if targeted else "cover",
                    error=type(exc).__name__,
                )
