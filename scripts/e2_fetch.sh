#!/usr/bin/env bash
# Pull E2 results (pilot and screen) from the shared filesystem through a running VM to the Spark:
#   scripts/e2_fetch.sh <vm> [--final]
# - run directories runs/e2_* (records, configs, env, markers and decayed HF exports; no checkpoints)
# - H100 E2 evaluations runs/_eval_h100/s0/*e2r* -> reports/eval/e2/
# - gate decisions reports/e2_screen/ (decisions.jsonl)
# - committed records reports/e2/<run>/ (metrics.jsonl, resolved config, env records, markers)
# --final: fail unless the current queue's DONE marker exists (watchdog before-stop: the VM keeps running and retries).
set -euo pipefail
cd "$(dirname "$0")/.."
source cloud/nebius/lib.sh
set +e +o pipefail
VM=${1:?vm}; FINAL=${2:-}
ip=$(vm_ip "$VM"); [[ -n $ip ]] || { echo "no IP for $VM"; exit 1; }
R="$SSH_USER@$ip:/mnt/tcelm/repo"
RS=(rsync -a -e "ssh ${SSH_OPTS[*]}")
"${RS[@]}" --exclude 'checkpoints/' --include 'e2_*/***' --exclude '*' "$R/runs/" runs/ && echo "fetched runs/e2_*"
mkdir -p reports/eval/e2 reports/e2_screen
"${RS[@]}" --include '*e2r*' --include 'logs/' --include 'logs/*e2r*' --exclude '*' "$R/runs/_eval_h100/s0/" reports/eval/e2/ \
  && echo "fetched E2 evals"
"${RS[@]}" "$R/reports/e2_screen/" reports/e2_screen/ 2>/dev/null && echo "fetched gate decisions"
for d in runs/e2_*/; do
  run=$(basename "$d"); mkdir -p "reports/e2/$run"
  cp -f "$d"metrics.jsonl "$d"config.resolved.yaml "$d"env_step*.json "$d"DONE "$d"STOPPED_AT_*.json "reports/e2/$run/" 2>/dev/null
done
if [[ $FINAL == --final ]]; then
  q=$(vm_ssh "$VM" 'grep -h "^JOB_RUN=" /etc/tcelm/job.env' | cut -d= -f2 | tr -d '"')
  vm_ssh "$VM" "test -f /mnt/tcelm/repo/runs/_queues/$q.DONE" || { echo "queue $q not finished"; exit 1; }
  echo "queue $q finished; final fetch complete"
fi
