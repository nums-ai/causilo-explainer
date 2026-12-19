#!/usr/bin/env bash
# Idempotent read-only monitoring. Never submits or modifies a job.
set -eu
track=$1
case "$track" in
  rq1) id=dbe516c9594945cf8e8a78af1813afad;;
  rq2) id=3aa9cc6c47eb402f9bef16755121a132;;
  missbench) id=f01790543dae430f82cf4bebfc2ecc40;;
  fast) id=ecc5034e3b5343bea0b0011391f90dae;;
  *) exit 2;;
esac
dest="experiments/runs/$track-$id"
mkdir -p "$dest"
exec 9>"$dest/lock"
flock -n 9 || exit 1
while :; do
  if nums status "$id" >"$dest/next"; then
    mv "$dest/next" "$dest/latest"
    cat "$dest/latest" >>"$dest/history"
    case "$(awk '/^Status:/{print $2}' "$dest/latest")" in
      RUNNING) nums logs "$id" >"$dest/tmp" && mv "$dest/tmp" "$dest/log" || true;;
      COMPLETED|SUCCEEDED|FAILED|CANCELLED|TIMEOUT|OUT_OF_MEMORY|FINISHED)
        nums logs "$id" >"$dest/tmp" && mv "$dest/tmp" "$dest/log" || true
        if nums results "$id" >"$dest/files" && nums fetch "$id" --output "$dest/output"; then
          file=$(find "$dest/output" -name scores.jsonl -print -quit)
          test -n "$file" || exit 3
          .venv/bin/python experiments/imputation/report.py "$file" "$track" >"$dest/report.json"
          exit 0
        fi;;
    esac
  fi
  sleep 360
done
