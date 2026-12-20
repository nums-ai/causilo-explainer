#!/usr/bin/env bash
# Idempotent read-only monitoring. Never submits or modifies a job.
set -eu
track=$1
id=$(awk -v key="$track" '$1==key{print $3}' experiments/imputation/receipts.tsv)
[[ "$id" =~ ^[a-f0-9]{32}$ ]] || exit 2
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
        if nums results "$id" >"$dest/files"; then
          if grep -q '^Status: FAILED' "$dest/files" &&
             grep -q '^Studio platform step failed during' "$dest/files" &&
             grep -q '^No saved files' "$dest/files"; then
            printf '%s\n' '{"rows":0,"failure":"studio_platform","coverage":{}}' >"$dest/report.json"
            exit 0
          fi
          if grep -q "^Status: CANCELLED" "$dest/files"; then
            if ! grep -q "^No saved files" "$dest/files"; then nums fetch "$id" --output "$dest/output" || exit 1; fi
            .venv/bin/python experiments/imputation/cancelled.py "$dest" >"$dest/partial.tmp" && mv "$dest/partial.tmp" "$dest/report.json"
            exit $?
          fi
          nums fetch "$id" --output "$dest/output" || exit 1
          file=$(find "$dest/output" -name scores.jsonl -print -quit)
          if [[ -z "$file" ]]; then file=$(.venv/bin/python experiments/imputation/extract.py "$dest/output"); fi
          if [[ "$track" = strict || "$track" = oof || "$track" = thin || "$track" = batch ]]; then
            .venv/bin/python -c 'import sys,pandas as pd; d=pd.read_json(sys.argv[1],lines=True); print(d.get("selected",pd.Series(dtype=str)).value_counts().to_json())' "$file" >"$dest/report.json"
            exit 0
          fi
          .venv/bin/python experiments/imputation/report.py "$file" "${track%_retry}" >"$dest/report.json"
          exit 0
        fi;;
    esac
  fi
  if [[ "${ONCE:-}" == 1 ]]; then exit 1; fi
  sleep 360
done
