#!/usr/bin/env bash
# Run a command and kill it (SIGTERM, then SIGKILL after 10 s) if the machine's available memory drops below
# MIN_AVAIL_GB (default 20; the owner asked for ~20 GiB free, 2026-12-03). On the DGX Spark the GPU allocates from system memory, so a runaway job freezes
# the whole desktop instead of failing (D-024); this keeps a margin for the OS. Complements the PyTorch cap in
# tcelm.utils.limit_gpu_memory, which does not see non-PyTorch allocations.
#   scripts/memguard.sh <command> [args...]        exit code: the command's, or 137 if memguard killed it
# Shared GPU lock (D-062, 2026-12-05: one GPU job at a time on the Spark across projects, e.g. the Prelude 9B study):
# the whole command runs while holding an exclusive flock on $GPU_LOCK (default ~/.spark_gpu.lock); the holder is
# written to $GPU_LOCK.holder. Our queue runner checks memory before it calls memguard; another project's job sets
# MEMGUARD_START_CHECK=1 so memguard itself waits until MemAvailable >= MIN_START_GB (45) for MIN_START_CHECKS (3)
# consecutive minutes after it gets the lock. GPU_LOCK=none disables the lock.
set -uo pipefail
MIN_KB=$(( ${MIN_AVAIL_GB:-20} * 1024 * 1024 ))
LOCK=${GPU_LOCK:-$HOME/.spark_gpu.lock}
if [[ $LOCK != none ]]; then
  exec 9>>"$LOCK"
  if ! flock -n 9; then
    echo "[memguard] waiting for the GPU lock $LOCK (held by: $(cat "$LOCK.holder" 2>/dev/null || echo unknown))" >&2
    until flock -w 300 9; do
      echo "[memguard] still waiting for the GPU lock (held by: $(cat "$LOCK.holder" 2>/dev/null || echo unknown))" >&2
    done
  fi
  echo "$(date -Is) pid $$ ${MEMGUARD_TAG:-$(basename "$PWD")}: $*" > "$LOCK.holder"
  trap 'rm -f "$LOCK.holder"' EXIT
fi
if [[ ${MEMGUARD_START_CHECK:-0} == 1 ]]; then
  ok=0
  while (( ok < ${MIN_START_CHECKS:-3} )); do
    avail=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
    if (( avail >= ${MIN_START_GB:-45} )); then ok=$(( ok + 1 )); else ok=0; fi
    (( ok < ${MIN_START_CHECKS:-3} )) && sleep 60
  done
fi
"$@" 9>&- &
PID=$!
trap 'kill -TERM $PID 2>/dev/null' INT TERM
[[ $LOCK != none ]] && trap 'rm -f "$LOCK.holder"' EXIT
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
