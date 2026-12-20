"""Ablate the prefix assumption on the eight tasks with no projected rows."""

import json
import subprocess
import sys

from .common import ROOT, record
from .frozen_group import case

if __name__ == "__main__":
    tasks = json.loads((ROOT / "tabarena_manifest.json").read_text())["tasks"]
    if len(sys.argv) > 1:
        case(next(t for t in tasks if t["task_id"] == int(sys.argv[1])), rescue=True)
    else:
        for task in [363613, 363618, 363627, 363628, 363630, 363679, 363683, 363699]:
            try:
                subprocess.run(
                    [sys.executable, "-u", "-m", "experiments.imputation.rank_sample", str(task)],
                    check=True,
                    timeout=290,
                )
            except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
                record(dataset=str(task), method="special", error=type(exc).__name__)
