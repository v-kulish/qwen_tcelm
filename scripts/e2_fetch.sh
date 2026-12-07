#!/usr/bin/env bash
# Pull E2 results (pilot and screen) from the shared filesystem through a running VM to the Spark:
#   scripts/e2_fetch.sh <vm> [--final]
# - run directories runs/e2_*, runs/a<k>_*, runs/hs_* (head-start screens), runs/swe_* (swe_llm arms) (records, configs, env, markers and decayed HF exports; no checkpoints);
#   export weights by parallel chunks (scripts/pfetch.sh)
# - H100 E2 evaluations runs/_eval_h100/s0/*e2r*, *e2h* -> reports/eval/e2/; A-track (tags ah<k>) -> reports/eval/a_track/;
#   swe screens runs/_eval_swe/ -> reports/eval/swe/
# - gate decisions reports/e2_screen/ (decisions.jsonl)
# - committed records reports/e2/<run>/, reports/a_track/<run>/, reports/headstart/<run>/, reports/swe/runs/<run>/ (metrics.jsonl, resolved config, env records, markers)
# - then the token-equivalent readout for every arm whose trunk finished (scripts/te_readout.py --all; descriptive)
# --final: fail unless the current queue's DONE marker exists (watchdog before-stop: the VM keeps running and retries).
set -euo pipefail
cd "$(dirname "$0")/.."
source cloud/nebius/lib.sh
set +e +o pipefail
VM=${1:?vm}; FINAL=${2:-}
ip=$(vm_ip "$VM"); [[ -n $ip ]] || { echo "no IP for $VM"; exit 1; }
R="$SSH_USER@$ip:/mnt/tcelm/repo"
RS=(rsync -a -e "ssh ${SSH_OPTS[*]}")
"${RS[@]}" --exclude 'checkpoints/' --exclude 'model.safetensors' --include 'e2_*/***' --include 'a[0-9]_*/***' \
  --include 'hs_*/***' --include 'swe_*/***' --exclude '*' "$R/runs/" runs/ \
  && echo "fetched runs/e2_*, runs/a<k>_*, runs/hs_*, runs/swe_* (model weights next)"
# model weights of the exports: parallel chunks with sha256 (the link can be slow per connection; D-062 Q10), only when
# the local copy is missing or differs in size
while read -r rsize rpath; do
  [[ -n ${rpath:-} ]] || continue
  lpath=${rpath#/mnt/tcelm/repo/}
  [[ -f $lpath && $(stat -c %s "$lpath") == "$rsize" ]] && continue
  mkdir -p "$(dirname "$lpath")"
  scripts/pfetch.sh "$VM" "$rpath" "$lpath" < /dev/null | tail -1
done < <(vm_ssh "$VM" "stat -c '%s %n' /mnt/tcelm/repo/runs/e2_*/exports/*/model.safetensors /mnt/tcelm/repo/runs/a[0-9]_*/exports/*/model.safetensors /mnt/tcelm/repo/runs/hs_*/exports/*/model.safetensors /mnt/tcelm/repo/runs/swe_*/exports/*/model.safetensors 2>/dev/null")
mkdir -p reports/eval/e2 reports/eval/a_track reports/e2_screen reports/eval/swe
"${RS[@]}" --include '*e2r*' --include '*e2h*' --include 'logs/' --exclude '*' "$R/runs/_eval_h100/s0/" reports/eval/e2/ \
  && echo "fetched E2 evals"
"${RS[@]}" --include '*_ah[0-9]*' --include 'logs/' --exclude '*' "$R/runs/_eval_h100/s0/" reports/eval/a_track/ \
  && echo "fetched A-track evals"
"${RS[@]}" --exclude '*.npz' "$R/runs/_eval_swe/" reports/eval/swe/ 2>/dev/null && echo "fetched swe evals"
"${RS[@]}" "$R/reports/e2_screen/decisions.jsonl" reports/e2_screen/ 2>/dev/null && echo "fetched gate decisions"  # only the gate log: the VM's notes are older copies
for d in runs/e2_*/ runs/a[0-9]_*/ runs/hs_*/ runs/swe_*/; do
  [[ -d $d && $d != *smoke* ]] || continue  # local Spark smoke runs are not arms
  run=$(basename "$d"); dst=reports/e2/$run; [[ $run == a[0-9]_* ]] && dst=reports/a_track/$run; [[ $run == hs_* ]] && dst=reports/headstart/$run
  [[ $run == swe_* ]] && dst=reports/swe/runs/$run
  mkdir -p "$dst"
  cp -f "$d"metrics.jsonl "$d"config.resolved.yaml "$d"env_step*.json "$d"DONE "$d"STOPPED_AT_*.json "$dst/" 2>/dev/null
done
"${PYTHON:-.venv/bin/python}" scripts/te_readout.py --all >/dev/null && echo "TE readout refreshed (reports/te_summary.md)"
if [[ $FINAL == --final ]]; then
  q=$(vm_ssh "$VM" 'grep -h "^JOB_RUN=" /etc/tcelm/job.env' | cut -d= -f2 | tr -d '"')
  vm_ssh "$VM" "test -f /mnt/tcelm/repo/runs/_queues/$q.DONE" || { echo "queue $q not finished"; exit 1; }
  echo "queue $q finished; final fetch complete"
fi
