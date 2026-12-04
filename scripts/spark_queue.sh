#!/usr/bin/env bash
# Spark-side GPU job queue (TASK_E1_addons_E2_prep §0): one GPU job at a time, each under scripts/memguard.sh (D-024),
# back to back. The queue file is re-read after every job, so jobs can be appended while it runs.
#   systemctl --user start tcelm-spark-queue   (the user service; lingering on, so it survives the desktop session)
# Queue lines: "<name> <command...>" ('#' comments). A job is done when runs/_spark_queue/<name>.DONE exists; a failed
# job gets <name>.FAILED (and is not retried until that file is removed), except a job memguard stopped for lack of
# memory, which is requeued (log kept as <name>.memfail<k>.log; at most MEMFAIL_MAX = 6 times). With nothing left, the runner waits and
# re-reads the file every 60 s; it exits when runs/_spark_queue/STOP exists.
set -uo pipefail
cd "$(dirname "$0")/.."
Q=${1:-configs/queues/spark.queue}
D=runs/_spark_queue; mkdir -p "$D"
PY=${PYTHON:-.venv/bin/python}; export PYTHON=$PY
next() {
  while read -r name cmd; do
    [[ -z ${name:-} || $name == \#* ]] && continue
    [[ -f $D/$name.DONE || -f $D/$name.FAILED ]] && continue
    printf '%s\t%s\n' "$name" "$cmd"; return 0
  done < "$Q"
  return 1
}
echo "[$(date '+%F %T')] spark queue started ($Q)"
while [[ ! -f $D/STOP ]]; do
  job=$(next) || { sleep 60; continue; }
  # start a job only when the machine has room for it on top of memguard's floor (other users' processes share the
  # unified memory; D-049): wait until MemAvailable >= MIN_START_GB (default 40)
  avail=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
  if (( avail < ${MIN_START_GB:-45} )); then
    [[ ${waited:-0} -eq 0 ]] && echo "[$(date '+%F %T')] waiting for memory: ${avail} GB available < ${MIN_START_GB:-45} GB"
    waited=1; okc=0; sleep 60; continue
  fi
  okc=$(( ${okc:-0} + 1 ))
  if (( okc < ${MIN_START_CHECKS:-3} )); then sleep 60; continue; fi  # stable for MIN_START_CHECKS minutes
  waited=0; okc=0
  name=${job%%$'\t'*}; cmd=${job#*$'\t'}
  echo "[$(date '+%F %T')] start $name: $cmd"
  echo "$name" > "$D/current"; t0=$SECONDS
  # jobs run at oom_score_adj 300 (more killable than the runner and watchdog services at 100; decisions 2026-12-04 pm §6)
  choom -n 300 -- scripts/memguard.sh bash -c "$cmd" > "$D/$name.log" 2>&1
  rc=$?
  if [[ $rc -eq 0 ]]; then date -Is > "$D/$name.DONE"; echo "[$(date '+%F %T')] done  $name in $(( (SECONDS - t0) / 60 )) min"
  elif [[ $rc -eq 137 ]] && grep -q '^\[memguard\]' "$D/$name.log" \
       && (( $(ls "$D/$name".memfail*.log 2>/dev/null | wc -l) < ${MEMFAIL_MAX:-6} )); then
    # memguard stopped it because the machine ran short (other processes share the memory; D-049): requeue it
    k=$(( $(ls "$D/$name".memfail*.log 2>/dev/null | wc -l) + 1 ))
    mv "$D/$name.log" "$D/$name.memfail$k.log"
    echo "[$(date '+%F %T')] memguard stopped $name after $(( (SECONDS - t0) / 60 )) min; requeued (attempt $k of ${MEMFAIL_MAX:-6})"
  else echo "rc=$rc" > "$D/$name.FAILED"; echo "[$(date '+%F %T')] FAILED $name (exit $rc), see $D/$name.log"; tail -5 "$D/$name.log"; fi
  rm -f "$D/current"
done
echo "[$(date '+%F %T')] spark queue stopped (STOP file)"
