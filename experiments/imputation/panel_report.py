"""Check the warm policy against the exact frozen seed-zero predictions."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

from .fixed_report import KEYS
from .paired import read
from .pooled_report import evaluate


def paired_times(records, expected):
    if len(expected) != 272 or not expected.index.is_unique or len(records) != 544:
        raise ValueError("Incomplete panel")
    if set(records.method) != {"native", "policy"} or records.duplicated(KEYS + ["method"]).any():
        raise ValueError("Invalid methods or duplicate scores")
    if not expected.groupby("dataset").size().eq(8).all():
        raise ValueError("Missing dataset")
    samples = []
    for method, ref in (("native", "native"), ("policy", "peer")):
        arm = records[records.method.eq(method)].set_index(KEYS).sort_index()
        if not arm.index.equals(expected.index):
            raise ValueError("Mismatched mask, split, device or condition")
        np.testing.assert_allclose(arm.loss, expected[ref], rtol=1e-5, atol=1e-7, equal_nan=False)
        w = np.stack(arm.warm_seconds)
        if w.shape != (272, 20) or not np.all(np.isfinite(w) & (w > 0)):
            raise ValueError("Invalid timing")
        samples.append(w)
    return np.stack(samples)


def summarize_panel(root):
    with redirect_stdout(StringIO()):
        prior = evaluate(root, special=True, tall=True)["light"]
    expected = prior[prior.index.get_level_values("seed") == 0].sort_index()
    records = pd.concat([read(root, f"panel_warm{i}") for i in range(4)])
    times = paired_times(records, expected)
    print("verified records", len(records))
    names = expected.index.get_level_values("dataset")
    summary = []
    for name, rows in [("all", np.ones(272, bool)), *((n, names == n) for n in names.unique())]:
        native, policy = np.quantile(times[:, rows], 0.95, axis=(1, 2))
        summary.append((name, native, policy, policy / native))
    return pd.DataFrame(summary, columns=["dataset", "native_p95_s", "policy_p95_s", "ratio"]), times


def report(root, export=False):
    summary, times = summarize_panel(root)
    if export:
        summary.to_csv(Path(__file__).with_name("panel_times.csv"), index=False, float_format="%.6f")
    print(summary.to_string(index=False))
    # Resample paired datasets, retaining their eight shifts and twenty repeats.
    shaped = times.reshape(2, 34, 160)
    rng = np.random.default_rng(42)
    ratios = []
    for _ in range(100):
        draws = rng.integers(0, 34, size=(100, 34))
        a, b = np.quantile(shaped[:, draws], 0.95, axis=(2, 3))
        ratios.extend(b / a)
    print("dataset bootstrap 95%", np.quantile(ratios, [0.025, 0.975]))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--export", action="store_true")
    report(Path("experiments/runs"), parser.parse_args().export)
