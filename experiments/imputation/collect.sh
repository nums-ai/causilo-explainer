#!/usr/bin/env bash
# Idempotent read-only monitoring. Never submits or modifies a job.
set -eu
track=$1
case "$track" in
  rq1) id=dbe516c9594945cf8e8a78af1813afad;;
  rq2) id=3aa9cc6c47eb402f9bef16755121a132;;
  missbench) id=f01790543dae430f82cf4bebfc2ecc40;;
  fast) id=ecc5034e3b5343bea0b0011391f90dae;;
  oof) id=a55a37548ef34e8a90ae93004f7cfc87;;
  batch) id=0dcf79c495624994b8f239e966f73180;;
  thin) id=139523fedf624a95b2dbc310e828d4e4;;
  numeric) id=054853879fb347e787b708bb0b58556a;;
  calibration) id=71f4336e075b48a68d8549f5cd312ea6;;
  inductive) id=f01e7a6574924bd193b62f033d1bd714;;
  supplement) id=acddc4f133ad4ca1b938055f3437694e;;
  ablation) id=ef04f6487c924201a94cbda5da7dbc0a;;
  remaining) id=97305db35e6c41058e06c35ad361dd32;;
  warm) id=d8232d08258d4d369f53060782e2be33;;
  *) exit 2;;
esac
dest="experiments/runs/$track-$id"
mkdir -p "$dest"
exec 9>"$dest/lock"
flock -w 400 9 || exit 1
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
          if [[ -z "$file" ]]; then file=$(.venv/bin/python experiments/imputation/extract.py "$dest/output"); fi
          if [[ "$track" = oof || "$track" = thin || "$track" = batch ]]; then
            .venv/bin/python -c 'import sys,pandas as pd; d=pd.read_json(sys.argv[1],lines=True); print(d.get("selected",pd.Series(dtype=str)).value_counts().to_json())' "$file" >"$dest/report.json"
            exit 0
          fi
          .venv/bin/python experiments/imputation/report.py "$file" "$track" >"$dest/report.json"
          exit 0
        fi;;
    esac
  fi
  sleep 360
done
