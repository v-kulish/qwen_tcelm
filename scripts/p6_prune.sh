#!/usr/bin/env bash
# Delete the rolling (non-milestone) checkpoints of finished runs (TASK_P6_E1 §3.5). Done per run inside the P6
# queue because the shared filesystem (256 GiB) cannot hold every run's rolling copies until the end.
#   scripts/p6_prune.sh <run> [<run> ...]
# A run is finished when runs/<run>/DONE exists, or a STOPPED_AT_<N>.json marker exists and its newest checkpoint is
# step N (a stopped trunk). Milestone checkpoints (branch points, stop steps, final steps) are never deleted.
set -uo pipefail
cd "$(dirname "$0")/.."
for run in "$@"; do
  d=runs/$run
  latest=$(ls -d "$d"/checkpoints/step_* 2>/dev/null | grep -v '\.tmp$' | sort | tail -1)
  stopped=""
  [[ -n $latest ]] && [[ -f $d/STOPPED_AT_${latest##*step_}.json ]] && stopped=1
  [[ -f $d/DONE || -n $stopped ]] || { echo "[prune] $run not finished: skipped"; continue; }
  for c in "$d"/checkpoints/step_*; do
    [[ -f $c/state.json && ! $c == *.tmp ]] || continue
    python3 -c "import json,sys; sys.exit(0 if json.load(open('$c/state.json')).get('milestone') else 1)" && continue
    echo "[prune] rm $c"; rm -rf "$c"
  done
done
