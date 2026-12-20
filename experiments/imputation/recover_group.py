"""Retry just the seven early stops from 14805 with unchanged model code."""

import json
import subprocess
import sys

from .common import ROOT
from .frozen_group import case

if __name__ == "__main__":
    if len(sys.argv) == 1:
        subprocess.run(
            [sys.executable, "-u", "-m", "experiments.imputation.recover_group", "child"],
            check=True,
            timeout=290,
        )
    else:
        tasks = json.loads((ROOT / "tabarena_manifest.json").read_text())["tasks"]
        case(next(t for t in tasks if t["task_id"] == 363683), seeds=[2])
