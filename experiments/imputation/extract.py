"""Recover compact JSON records from the verified, complete Studio result log."""

import hashlib
import json
import sys
from pathlib import Path


def recover(directory):
    root = Path(directory)
    log = root / "studio.log"
    manifest_path = root / "nums-studio-manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        expected = next(row["sha256"] for row in manifest["files"] if row["path"] == "studio.log")
    elif root.parent.name == "budget-b3b4ad0f214248e89790282306b41ac4":
        # 14530 exited after scoring. No platform manifest. Two separately fetched
        # snapshots matched each other and the size listed by nums results.
        expected = "9c47501cae3eca41921fb3d9bb82384b1fd321e5123813a831dac79677278c8e"
    else:
        raise ValueError("Missing Studio manifest")
    if hashlib.sha256(log.read_bytes()).hexdigest() != expected:
        raise ValueError("Studio log hash mismatch")
    records = []
    for line in log.read_text(errors="replace").splitlines():
        if not line.startswith("{") or '"dataset":' not in line:
            continue
        row = json.loads(line)
        if "dataset" in row and any(k in row for k in ("error", "seconds", "selected", "replay")):
            records.append(line)
    if not records:
        raise ValueError("No per-condition results")
    path = root.parent / "scores.jsonl"
    path.write_text("\n".join(records) + "\n")
    return path


if __name__ == "__main__":
    print(recover(sys.argv[1]))
