#!/usr/bin/env bash
# Live progress of a VM's job or queue in the terminal (read-only: never starts, stops or changes anything).
#   cloud/nebius/progress.sh <vm> [--every STEPS] [--poll SECONDS] [--for MINUTES]
# Prints a status line every STEPS optimizer steps (default 120 ≈ 20 min on 1 H100 at ~10 s/step) and, as soon
# as they happen: validation results, a finished run, VM state changes (preemption), stale metrics (> 10 min),
# a failed job service and new error lines in the job log. Polls every SECONDS (default 60). Exits when the
# job/queue is finished, or after MINUTES if given. Run the watchdog separately (it restarts preempted VMs).
source "$(dirname "$0")/lib.sh"
# A polling loop must survive transient CLI/API/SSH failures: no errexit/pipefail here (lib.sh sets them).
set +e +o pipefail
VM=${1:?usage: $0 <vm> [--every STEPS] [--poll SECONDS] [--for MINUTES]}; shift
EVERY=120; POLL=60; FOR_MIN=0
while [[ $# -gt 0 ]]; do case $1 in
  --every) EVERY=$2; shift 2 ;; --poll) POLL=$2; shift 2 ;; --for) FOR_MIN=$2; shift 2 ;;
  *) die "unknown option $1" ;; esac; done
SF="$STATE_DIR/$VM.env"; [[ -f $SF ]] || die "no $SF (set a job with gpu_vm.sh first)"
KIND=$(grep '^JOB_KIND=' "$SF" | cut -d= -f2); NAME=$(grep '^JOB_RUN=' "$SF" | cut -d= -f2)
QFILE=$(grep '^JOB_QUEUE=' "$SF" | cut -d= -f2 || true)
PSTATE=$(mktemp "$STATE_DIR/.progress_${VM}_XXXX"); trap 'rm -f "$PSTATE"' EXIT
END=$(( $(date +%s) + FOR_MIN * 60 ))
echo "[$(date +%H:%M)] watching $VM ($KIND:$NAME): a line every $EVERY steps, polling every ${POLL}s$( \
  [[ $FOR_MIN -gt 0 ]] && echo ", for $FOR_MIN min")"
while true; do
  vs=""   # retry: single nebius API calls fail now and then for a few seconds
  for _ in 1 2 3; do vs=$(vm_state "$VM" 2>/dev/null); [[ -n $vs && $vs != NOT_FOUND ]] && break; sleep 5; done
  [[ -n $vs && $vs != NOT_FOUND ]] || vs=UNKNOWN
  probe=""
  if [[ $vs == RUNNING || $vs == UNKNOWN ]]; then   # UNKNOWN: CLI unavailable; try SSH to the cached IP
    probe=$(vm_ssh "$VM" python3 - "$KIND" "$NAME" "$QFILE" < "$NEB_DIR/remote/progress_probe.py" 2>/dev/null || true)
  fi
  rc=0
  python3 "$NEB_DIR/progress_fmt.py" --state "$PSTATE" --vm "$VM" --vm-state "$vs" --every "$EVERY" \
    --price-cap "${PRICE_CAP_PER_GPU_H:-3}" <<< "$probe" || rc=$?
  [[ $rc -eq 3 ]] && exit 0
  [[ $FOR_MIN -gt 0 && $(date +%s) -ge $END ]] && exit 0
  sleep "$POLL"
done
