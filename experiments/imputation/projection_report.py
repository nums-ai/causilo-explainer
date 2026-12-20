"""Combine unchanged observed-only cases and row-local projection results."""

import argparse
import json
from pathlib import Path

import pandas as pd

from .paired import KEY, read, wide_part
from .report import report


def compare(base, projection):
    key = KEY + ["split", "mask", "device"]
    obs = base[base.method == "observed"]
    if len(obs) != len(projection) or projection.projected.isna().any():
        raise ValueError("Incomplete projection ledger")
    full = obs.merge(projection[key + ["projected"]], on=key, validate="one_to_one")
    if len(full) != len(obs):
        raise ValueError("Projection key mismatch")
    modified = projection[projection.projected > 0].assign(method="observed")
    if (
        not {"nrmse", "macro_f1"}.issubset(modified.columns)
        or modified[["nrmse", "macro_f1"]].isna().all(axis=1).any()
    ):
        raise ValueError("Unscored projection")
    return pd.concat(
        [base[base.method != "observed"], full[full.projected == 0], modified], ignore_index=True
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("size", choices=[25, 32, 34], type=int)
    n = parser.parse_args().size
    root = Path("experiments/runs")
    tasks = ["inductive", "inductive_regular"]
    runs = ["projsmall"]
    if n >= 32:
        tasks.append("inductive_large")
        runs.append("projlarge")
    frames = [read(root, name) for name in tasks]
    if n == 34:
        frames.append(read(root, "inductive_wide"))
        frames.extend(wide_part(read(root, name), "recon") for name in ("binarywide", "mixedwide"))
        runs.append("projwide")
    base = pd.concat(frames, ignore_index=True)
    if len(base) != n * 36:
        raise ValueError("Missing base cases")
    path = root / f"projected{n}.jsonl"

    def summarize(data):
        data.to_json(path, orient="records", lines=True, double_precision=15)
        info = report(path, "inductive_all")
        return {k: v for k, v in info.items() if k.startswith("paired_")}

    print(json.dumps(summarize(base)))
    projection = pd.concat([read(root, name) for name in runs], ignore_index=True)
    print(json.dumps(summarize(compare(base, projection))))


if __name__ == "__main__":
    main()
