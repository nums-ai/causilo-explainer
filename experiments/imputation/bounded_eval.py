"""One hard-limited process per wide condition. No legacy comparisons rerun."""

import argparse
import hashlib
import json
import subprocess
import sys
import time

from .bounded import reconstruct
from .common import ROOT, measure, record
from .inductive import reconstruction
from .rq2 import load, mask

PATTERNS = ("mcar10", "mcar30", "mar30", "block30")


def case(task, pattern, seed, project=False, reverse=False, boost=False, guard=False):
    t = next(
        t
        for t in json.loads((ROOT / "tabarena_manifest.json").read_text())["tasks"]
        if t["task_id"] == task
    )
    a, b, _, _, sha = load(t)
    x = mask(a, a, pattern, seed)
    q = mask(a, b, pattern, seed + 1000)
    common = dict(
        dataset=t["dataset_name"],
        shift=pattern,
        seed=seed,
        split=sha,
        mask=hashlib.sha256(x.isna().values.tobytes() + q.isna().values.tobytes()).hexdigest(),
    )

    def evaluate(run):
        out, stats = reconstruct(
            x, q, run=run, project=project, reverse=reverse, boost=boost, guard=guard
        )
        return dict(**stats, **reconstruction(x, q, b, out))

    measure(
        dict(
            **common,
            method="boost" if boost else "reverse" if reverse else "project" if project else "bounded",
        ),
        evaluate,
    )
    if project or reverse or boost:
        return

    def median(run):
        return reconstruction(x, q, b, run.complete(x, q, "median")[1])

    measure(dict(**common, method="median"), median)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", type=int, choices=(363677, 363683))
    parser.add_argument("--pattern", choices=PATTERNS)
    parser.add_argument("--seed", type=int, choices=range(3))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--boost", action="store_true")
    mode.add_argument("--project", action="store_true")
    mode.add_argument("--reverse", action="store_true")
    parser.add_argument("--guard", action="store_true")
    args = parser.parse_args()
    if args.guard and not args.boost:
        parser.error("--guard requires --boost")
    if args.pattern:
        case(args.task, args.pattern, args.seed, args.project, args.reverse, args.boost, args.guard)
        return
    stop = time.monotonic() + 1500
    for pattern in ("block30",) if args.project or args.guard else PATTERNS:
        for seed in range(3):
            # The block path is exactly 14764, reused after verifying hashes.
            if args.reverse and pattern == "block30":
                continue
            started = time.monotonic()
            try:
                if stop - started <= 0:
                    raise TimeoutError("Sweep deadline")
                subprocess.run(
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "experiments.imputation.bounded_eval",
                        str(args.task),
                        "--pattern",
                        pattern,
                        "--seed",
                        str(seed),
                        *(["--guard"] if args.guard else []),
                        *(["--boost"] if args.boost else []),
                        *(["--reverse"] if args.reverse else []),
                        *(["--project"] if args.project else []),
                    ],
                    check=True,
                    timeout=min(290, stop - started),
                )
                print(
                    json.dumps(
                        dict(
                            task=args.task,
                            pattern=pattern,
                            seed=seed,
                            wall_seconds=time.monotonic() - started,
                        )
                    ),
                    flush=True,
                )
            except (subprocess.TimeoutExpired, subprocess.CalledProcessError, TimeoutError) as e:
                record(
                    dataset=str(args.task),
                    shift=pattern,
                    seed=seed,
                    method="boost"
                    if args.boost
                    else "reverse"
                    if args.reverse
                    else "project"
                    if args.project
                    else "bounded",
                    error=type(e).__name__,
                    seconds=time.monotonic() - started,
                )


if __name__ == "__main__":
    main()
