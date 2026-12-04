#!/usr/bin/env bash
# Alert when the H100 VM has been STOPPED for > 15 min while its queue is unfinished (planning-agent decisions
# 2026-12-04 pm §6): the watchdog restarts preempted VMs at once, so a long stop means the watchdog is down or spot
# capacity is missing. Writes cloud/nebius/state/alerts.log (watched by the agent session, which notifies the owner)
# and a desktop notification. Runs as the user service tcelm-vm-alert.
cd "$(dirname "$0")/.."
export PATH=$HOME/.nebius/bin:$PATH NEB_PROFILE=tcelm-sa
source cloud/nebius/lib.sh >/dev/null 2>&1
set +e +o pipefail
VM=${1:-tcelm-a}; LIMIT=${ALERT_STOPPED_MIN:-15}
since=""; alerted=""
while true; do
  st=$(vm_state "$VM" 2>/dev/null || echo UNKNOWN)
  done_file=cloud/nebius/state/$VM.done
  if [[ $st == STOPPED && ! -f $done_file ]]; then
    [[ -z $since ]] && since=$(date +%s)
    mins=$(( ($(date +%s) - since) / 60 ))
    if (( mins >= LIMIT )) && [[ -z $alerted ]]; then
      msg="ALERT $VM STOPPED for ${mins} min with its queue unfinished (watchdog down or no spot capacity)"
      echo "[$(date -Is)] $msg" >> cloud/nebius/state/alerts.log
      DISPLAY=:1 notify-send -u critical "tcelm H100" "$msg" 2>/dev/null
      alerted=1
    fi
  else
    [[ -n $alerted ]] && echo "[$(date -Is)] cleared: $VM state $st" >> cloud/nebius/state/alerts.log
    since=""; alerted=""
  fi
  sleep 60
done
