#!/usr/bin/env bash
# Pull P6 results from the shared filesystem (through a running VM) to the Spark (TASK_P6_E1 §3.4 step 6, §3.5):
#   scripts/p6_fetch.sh <vm> [--final]
# - run directories of every P6 run (records + decayed HF exports, no checkpoints) -> runs/<run>/
# - H100 evaluation outputs runs/_eval_h100/s<k>/ -> reports/eval/s<k>/h100/
# - the VM's environment freeze runs/_env/ -> env/
# - the committed run records: reports/baseline_s<k>/{trunk,branch_d2p5B,branch_d5B}/ (metrics, resolved config,
#   env records, markers)
# --final: fail unless the P6 queue is finished and every expected eval output is present (watchdog before-stop).
set -euo pipefail
cd "$(dirname "$0")/.."
source cloud/nebius/lib.sh
set +e +o pipefail   # keep going on runs that do not exist yet
VM=${1:?vm}; FINAL=${2:-}
ip=$(vm_ip "$VM"); [[ -n $ip ]] || { echo "no IP for $VM"; exit 1; }
R="$SSH_USER@$ip:/mnt/tcelm/repo"
RS=(rsync -a -e "ssh ${SSH_OPTS[*]}")
for k in 1 2 3 4; do
  for run in baseline_s$k baseline_s${k}_d2p5B baseline_s${k}_d5B; do
    "${RS[@]}" --exclude 'checkpoints/' "$R/runs/$run/" "runs/$run/" 2>/dev/null || continue
    case $run in *_d2p5B) sub=branch_d2p5B ;; *_d5B) sub=branch_d5B ;; *) sub=trunk ;; esac
    mkdir -p "reports/baseline_s$k/$sub"
    cp -f runs/$run/metrics.jsonl runs/$run/config.resolved.yaml runs/$run/env_step*.json "reports/baseline_s$k/$sub/" 2>/dev/null
    cp -f runs/$run/DONE runs/$run/STOPPED_AT_*.json "reports/baseline_s$k/$sub/" 2>/dev/null
    echo "fetched runs/$run"
  done
done
for k in 0 1 2 3 4; do
  mkdir -p reports/eval/s$k/h100
  "${RS[@]}" "$R/runs/_eval_h100/s$k/" "reports/eval/s$k/h100/" 2>/dev/null && echo "fetched eval s$k"
done
"${RS[@]}" "$R/runs/_env/" env/ 2>/dev/null && echo "fetched env"
"${RS[@]}" "$R/runs/_queues/p6"* runs/_queues/ 2>/dev/null
if [[ $FINAL == --final ]]; then
  set -e
  test -f runs/_queues/p6.DONE
  for f in reports/eval/s{0,1,2,3,4}/h100/{docval,packed,bench}_2p5B.json reports/eval/s{0,1,2}/h100/{docval,packed,bench}_5B.json \
           reports/eval/s0/h100/{docval,packed,bench}_10B.json; do test -s "$f" || { echo "missing $f"; exit 1; }; done
  ls runs/baseline_s{1,2,3,4}_d2p5B/exports/*decayed*/model.safetensors runs/baseline_s{1,2}_d5B/exports/*decayed*/model.safetensors
  echo "final fetch complete"
fi
