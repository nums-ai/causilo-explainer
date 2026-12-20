"""Preserve cancelled snapshots separately from verified complete results."""

import hashlib
import json
import re
import sys
from pathlib import Path


def snapshot(root):
    files = (root / "files").read_text()
    assert "Status: CANCELLED" in files
    match = re.search(r"([0-9,]+) bytes\s+studio.log", files)
    if not match:
        if "No saved files" not in files:
            raise ValueError("Missing listing")
        return dict(status="cancelled", records=0)
    raw = (root / "output/studio.log").read_bytes()
    if len(raw) != int(match[1].replace(",", "")):
        raise ValueError("Incomplete snapshot")
    rows = []
    for line in raw.splitlines():
        if line.startswith(b'{"') and b'"dataset":' in line:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if "seconds" in row:
                rows.append(row)
    (root / "partial.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return dict(
        status="cancelled",
        records=len(rows),
        manifest_verified=False,
        sha256=hashlib.sha256(raw).hexdigest(),
    )


if __name__ == "__main__":
    print(json.dumps(snapshot(Path(sys.argv[1]))))
