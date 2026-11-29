#!/usr/bin/env bash
# Keeps preemptible training VMs alive and stops them when their job is done. Run it on any always-on
# machine with the nebius CLI (e.g. the DGX Spark) inside tmux/screen or as a user systemd service:
#   cloud/nebius/watchdog.sh tcelm-s1 tcelm-s2 [--delete-when-done]
# Per VM, every WATCH_INTERVAL_S seconds:
#   STOPPED  and job not done -> preempted (or stopped): `nebius compute instance start` (retries until capacity)
#   RUNNING                   -> SSH: DONE marker? -> stop the VM (or delete with --delete-when-done);
#                                otherwise print progress and warn if metrics.jsonl is stale (> 30 min)
#   ERROR                     -> report; needs a human (delete + re-create; checkpoints are on the filesystem)
source "$(dirname "$0")/lib.sh"
DELETE=0; VMS=()
for a in "$@"; do [[ $a == --delete-when-done ]] && DELETE=1 || VMS+=("$a"); done
[[ ${#VMS[@]} -gt 0 ]] || die "usage: $0 <vm> [<vm> ...] [--delete-when-done]"
LOG="$STATE_DIR/watchdog.log"
declare -A RESTARTS
note(){ echo "[$(date -Is)] $*" | tee -a "$LOG" >&2; }
job_of(){ local f="${STATE_DIR:?}/${1:?}.env"; [[ -f $f ]] && grep '^JOB_RUN=' "$f" | cut -d= -f2; }
kind_of(){ local f="${STATE_DIR:?}/${1:?}.env"; [[ -f $f ]] && grep '^JOB_KIND=' "$f" | cut -d= -f2; }
while true; do
  active=0
  for vm in "${VMS[@]}"; do
    done_file="${STATE_DIR:?}/${vm:?}.done"
    [[ -f $done_file ]] && continue
    active=$((active+1))
    st=$(vm_state "$vm"); run_name=$(job_of "$vm"); kind=$(kind_of "$vm")
    case $st in
      STOPPED)
        RESTARTS[$vm]=$(( ${RESTARTS[$vm]:-0} + 1 ))
        note "$vm STOPPED (preempted?) -> start (attempt ${RESTARTS[$vm]})"
        run nebius compute instance start --id "$(vm_id "$vm")" --async >/dev/null 2>&1 \
          || note "$vm start failed (no spot capacity / price above cap?); will retry" ;;
      RUNNING)
        cur=$run_name
        if [[ $kind == preflight ]]; then marker="/mnt/tcelm/repo/runs/_preflight_$vm.DONE"
        elif [[ $kind == queue ]]; then marker="/mnt/tcelm/repo/runs/_queues/$run_name.DONE"
          cur=$(vm_ssh "$vm" "cat /mnt/tcelm/repo/runs/_queues/$run_name.current 2>/dev/null" 2>/dev/null || true)
        else marker="/mnt/tcelm/repo/runs/$run_name/DONE"; fi
        if vm_ssh "$vm" "test -f $marker" 2>/dev/null; then
          note "$vm job $kind:$run_name DONE -> $([[ $DELETE == 1 ]] && echo delete || echo stop) VM"
          if [[ $DELETE == 1 ]]; then run nebius compute instance delete --id "$(vm_id "$vm")"
          else run nebius compute instance stop --id "$(vm_id "$vm")"; fi
          date -Is > "$done_file"
          continue
        fi
        prog=$(vm_ssh "$vm" "f=/mnt/tcelm/repo/runs/$cur/metrics.jsonl; [ -f \$f ] || exit 0;
               age=\$(( \$(date +%s) - \$(stat -c %Y \$f) )); tail -1 \$f | jq -c --argjson age \$age \
               '{step, loss, tokens_per_s, mfu, stale_s: \$age}' 2>/dev/null" 2>/dev/null || echo "(ssh unavailable)")
        note "$vm RUNNING $kind:$run_name${cur:+ ($cur)} $prog"
        if [[ $prog == *stale_s* ]] && [[ $(jq -r .stale_s <<<"$prog" 2>/dev/null || echo 0) -gt 1800 ]]; then
          note "WARNING $vm: no new metrics for >30 min; check: cloud/nebius/gpu_vm.sh logs $vm"
        fi ;;
      STARTING|STOPPING|CREATING) note "$vm $st" ;;
      ERROR) note "ALERT $vm in ERROR state: delete and re-create it (runs/checkpoints are on the filesystem)" ;;
      NOT_FOUND) note "$vm not found (deleted?)"; date -Is > "$done_file" ;;
      *) note "$vm state=$st" ;;
    esac
  done
  [[ $active -eq 0 ]] && { note "all jobs done"; exit 0; }
  sleep "$WATCH_INTERVAL_S"
done
