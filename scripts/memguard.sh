#!/usr/bin/env bash
# Run a command and kill it (SIGTERM, then SIGKILL after 10 s) if the machine's available memory drops below
# MIN_AVAIL_GB (default 20; the owner asked for ~20 GiB free, 2026-12-03). On the DGX Spark the GPU allocates from system memory, so a runaway job freezes
# the whole desktop instead of failing (D-024); this keeps a margin for the OS. Complements the PyTorch cap in
# tcelm.utils.limit_gpu_memory, which does not see non-PyTorch allocations.
#   scripts/memguard.sh <command> [args...]        exit code: the command's, or 137 if memguard killed it
set -uo pipefail
MIN_KB=$(( ${MIN_AVAIL_GB:-20} * 1024 * 1024 ))
"$@" &
PID=$!
trap 'kill -TERM $PID 2>/dev/null' INT TERM
while kill -0 $PID 2>/dev/null; do
  AVAIL=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
  if (( AVAIL < MIN_KB )); then
    echo "[memguard] MemAvailable $(( AVAIL / 1024 / 1024 )) GB < ${MIN_AVAIL_GB:-20} GB: killing $* (pid $PID)" >&2
    pkill -TERM -P $PID 2>/dev/null; kill -TERM $PID 2>/dev/null
    for _ in $(seq 10); do kill -0 $PID 2>/dev/null || break; sleep 1; done
    pkill -KILL -P $PID 2>/dev/null; kill -KILL $PID 2>/dev/null
    wait $PID 2>/dev/null
    exit 137
  fi
  sleep 2
done
wait $PID
