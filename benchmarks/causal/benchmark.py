"""Studio entry point for causal direction feasibility experiments."""

import argparse
import json
import os
import sys
from contextlib import redirect_stdout
from importlib.metadata import version
from pathlib import Path

import numpy as np
import scm
from adapter import Regression


def throughput(model: Regression) -> list:
    rows = []
    for n in (128, 512):
        pairs = [scm.sample("sine", seed, n) for seed in range(100, 104)]
        tables = [(x[:, 0], x[:, 1], q[:, 0]) for x, q in pairs]
        for quantiles in (False, True):
            for batch in (False, True):
                start = len(model.calls)
                for _ in range(6):
                    values = model.infer(tables, quantiles, batch)
                if not batch:
                    reference = np.array(values)
                seconds = [r["seconds"] for r in model.calls[start + 1 :]]
                rows.append(
                    dict(
                        n=n,
                        quantiles=quantiles,
                        batch=batch,
                        first_seconds=model.calls[start]["seconds"],
                        warm_p50=np.median(seconds),
                        warm_p95=np.percentile(seconds, 95),
                        warm_tables_per_second=len(tables) / np.mean(seconds),
                        max_abs_difference=np.max(abs(reference - values)).item(),
                    )
                )
    return rows


def run(stage: str, mode: str, budget: int | None, batch_size: int) -> dict:
    data = dict(
        stage=stage,
        mode=mode,
        budget=budget,
        batch_size=batch_size,
        versions={k: version(k) for k in ("numpy", "scipy", "causilo", "torch", "causal-learn")},
    )
    if stage == "J0":
        return dict(data, validation=scm.validate())
    if stage == "MSS":
        from track_b import baselines

        if mode != "full" or not budget:
            raise ValueError("Specify full and a context budget")
        rows = []
        with (Path(os.environ["RESULT_DIR"]) / "MSS.jsonl").open("x") as stream:
            for row in baselines(budget):
                rows.append(row)
                print(json.dumps(row, allow_nan=False, default=convert), file=stream, flush=True)
                if len(rows) % 100 == 0:
                    print("MSS", len(rows), file=sys.stderr, flush=True)
        return dict(data, device="cpu", rows=rows)
    model = Regression()
    data.update(
        device=model.cuda.get_device_name(),
        estimators=1,
        random_state=42,
        model_version="1.5",
        calls=model.calls,
    )
    root = Path(os.environ["RESULT_DIR"])
    try:
        if stage in ("MATCH", "SINGLE"):
            from external import compare

            return dict(data, **compare(model, root / "timing.jsonl", stage == "SINGLE"))
        if stage == "EXT":
            from external import evaluate

            return dict(data, **evaluate(model, root / "pairs.jsonl", mode == "pilot"))
        if stage == "J1":
            return dict(data, throughput=throughput(model))
        track = __import__({"CONF": "confirm", "HYBRID": "hybrid"}.get(stage, "track_" + stage.lower()))
        rows = []
        with (root / f"{stage}.jsonl").open("x") as stream:
            for row in track.run(model, mode == "pilot", budget, batch_size):
                rows.append(row)
                print(json.dumps(row, allow_nan=False, default=convert), file=stream, flush=True)
                if len(rows) % 10 == 1:
                    print(stage, len(rows), len(model.calls), file=sys.stderr, flush=True)
        return dict(data, rows=rows)
    finally:
        (root / "calls.json").write_text(json.dumps(model.calls))


def convert(value: object) -> object:
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    raise TypeError(type(value))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage", choices=["J0", "J1", "A", "B", "MSS", "EXT", "CONF", "MATCH", "SINGLE", "HYBRID"]
    )
    parser.add_argument("mode", nargs="?", default="pilot", choices=["pilot", "full"])
    parser.add_argument("--budget", type=int, choices=[128, 512])
    parser.add_argument("--batch-size", type=int, default=1, choices=[1, 2, 4])
    args = parser.parse_args()
    with redirect_stdout(sys.stderr):
        result = run(args.stage, args.mode, args.budget, args.batch_size)
    print(json.dumps(result, allow_nan=False, default=convert))
