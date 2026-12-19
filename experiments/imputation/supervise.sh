#!/usr/bin/env bash
# Run at the worktree root on linked node-05. Never submit or reorder jobs.
set -eu
source /opt/gpu-studio/use.sh
root=experiments/runs
mkdir -p "$root"
exec 8>"$root/supervisor.lock"
flock -n 8 || exit 1
while true; do
  states=$(squeue -u "$USER" -h -o '%i %T') || { sleep 90; continue; }
  next=""
  oldest=9223372036854775807
  complete=1
  while read -r track job id; do
    dir="$root/$track-$id"
    if [[ -s "$dir/report.json" ]]; then continue; fi
    complete=0
    state=$(awk -v key="$job" '$1==key{print $2}' <<<"$states")
    if [[ "$state" == PENDING ]]; then continue; fi
    stamp=$(stat -c %Y "$dir/attempt" 2>/dev/null || stat -c %Y "$dir/log" 2>/dev/null || echo 0)
    if [[ "$state" != RUNNING && ! -e "$dir/final-attempt" ]]; then stamp=-1; fi
    if (( stamp < oldest )); then
      oldest=$stamp
      next=$track
      request=$id
      current=$state
    fi
  done <experiments/imputation/receipts.tsv
  if (( complete )); then exit 0; fi
  if [[ -n "$next" ]]; then
    dir="$root/$next-$request"
    mkdir -p "$dir"
    touch "$dir/attempt"
    echo "$(date -u) $next ${current:-finalizing}"
    if [[ "$current" == RUNNING ]]; then
      nums logs "$request" >"$dir/live" && test -s "$dir/live" && mv "$dir/live" "$dir/log" || true
    else
      touch "$dir/final-attempt"
      ONCE=1 bash experiments/imputation/collect.sh "$next" >>"$root/$next.monitor" 2>&1 || true
    fi
  fi
  sleep 90
done
