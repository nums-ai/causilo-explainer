"""Recover compact JSON records from the verified, complete Studio result log."""

import hashlib
import json
import sys
from pathlib import Path


def recover(directory):
    root = Path(directory)
    log = root / "studio.log"
    manifest = json.loads((root / "nums-studio-manifest.json").read_text())
    expected = next(row["sha256"] for row in manifest["files"] if row["path"] == "studio.log")
    if hashlib.sha256(log.read_bytes()).hexdigest() != expected:
        raise ValueError("Studio log hash mismatch")
    records = []
    for line in log.read_text(errors="replace").splitlines():
        if not line.startswith("{") or '"dataset":' not in line:
            continue
        row = json.loads(line)
        if "dataset" in row and any(k in row for k in ("error", "seconds", "selected")):
            records.append(line)
    if not records:
        raise ValueError("No per-condition results")
    path = root.parent / "scores.jsonl"
    path.write_text("\n".join(records) + "\n")
    return path


if __name__ == "__main__":
    print(recover(sys.argv[1]))
