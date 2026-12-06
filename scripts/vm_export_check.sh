#!/usr/bin/env bash
# Before deleting anything on the shared filesystem (D-071 D2): (1) the Spark holds a byte-identical copy of every
# export on the VM (sha256 of every file under runs/*/exports/, hashed on the VM and checked here), and (2) nothing in
# the run logs, queue files, resolved configs or job env refers to the paths to be deleted.
#   scripts/vm_export_check.sh <vm> <path to be deleted, repo-relative> [...]
# -> reports/ops/vm_export_check_<date>.txt; exit 0 only if every export matches and no reference is found.
# Deletes nothing.
set -uo pipefail
cd "$(dirname "$0")/.."
source cloud/nebius/lib.sh
VM=${1:?vm}; shift
OUTD=reports/ops; mkdir -p "$OUTD"; OUT=$OUTD/vm_export_check_$(date +%Y-%m-%d_%H%M).txt
TMP=$(mktemp -d)
{
echo "# VM export check $(date -Is) on $VM; to be deleted: $*"
vm_ssh "$VM" "cd /mnt/tcelm/repo && find runs -path '*/exports/*' -type f ! -path '*/checkpoints/*' -print0 | xargs -0 -P 8 -n 4 sha256sum" \
  > "$TMP/vm.sha256" || { echo "hashing on the VM failed"; exit 1; }
n=$(wc -l < "$TMP/vm.sha256"); echo "files under runs/*/exports on the VM: $n"
missing=0; bad=0; ok=0
while read -r h p; do
  if [[ ! -f $p ]]; then echo "MISSING on the Spark: $p"; missing=$((missing + 1)); continue; fi
  [[ $(sha256sum "$p" | cut -d' ' -f1) == "$h" ]] && ok=$((ok + 1)) || { echo "DIFFERS: $p"; bad=$((bad + 1)); }
done < "$TMP/vm.sha256"
echo "exports: $ok identical, $missing missing on the Spark, $bad differ"
refs=0
for p in "$@"; do
  hits=$(vm_ssh "$VM" "cd /mnt/tcelm/repo && grep -rlF -- '$p' runs/*/*.log runs/*/config.resolved.yaml runs/_queues runs/_eval_h100 configs/queues /etc/tcelm/job.env 2>/dev/null" || true)
  if [[ -n $hits ]]; then echo "REFERENCED: $p in:"; echo "$hits" | sed 's/^/  /'; refs=$((refs + 1)); else echo "no reference: $p"; fi
  vm_ssh "$VM" "cd /mnt/tcelm/repo && for c in $p; do [[ -f \$c/state.json ]] && python3 -c \"import json,sys; s=json.load(open('\$c/state.json')); print('$p', 'milestone' if s.get('milestone') else 'rolling', 'step', s.get('step'))\"; du -sh \$c; done" || true
done
echo "references found: $refs"
[[ $missing == 0 && $bad == 0 && $refs == 0 ]] && echo "RESULT: OK" || echo "RESULT: NOT OK"
} 2>&1 | tee "$OUT"
rm -rf "$TMP"
grep -q "^RESULT: OK" "$OUT"
