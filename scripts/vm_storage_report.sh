#!/usr/bin/env bash
# Inventory of the H100 VM's shared filesystem (swe integration §2.2, storage report): free space, size by top-level
# area, and every training checkpoint with its step, milestone flag and size, plus the exports' total per run.
#   scripts/vm_storage_report.sh <vm>    -> reports/ops/vm_storage_<date>.txt
# Read-only: deletes nothing.
set -uo pipefail
cd "$(dirname "$0")/.."
export PATH=$HOME/.nebius/bin:$PATH
source cloud/nebius/lib.sh
VM=${1:?vm}
OUTD=reports/ops; mkdir -p "$OUTD"; OUT=$OUTD/vm_storage_$(date +%Y-%m-%d_%H%M).txt
{
echo "# VM storage inventory $(date -Is) on $VM"
vm_ssh "$VM" 'bash -s' <<'EOF'
set -u
echo "## df"; df -h /mnt/tcelm / | sed 's/^/  /'
echo "## top level (du)"; du -sh /mnt/tcelm/* 2>/dev/null | sort -h | sed 's/^/  /'
echo "## repo areas"; cd /mnt/tcelm/repo && du -sh data runs .venv 2>/dev/null | sed 's/^/  /'
echo "## data"; du -sh data/* 2>/dev/null | sort -h | sed 's/^/  /'
echo "## runs: checkpoints / exports / rest (GB)"
for r in runs/*/; do
  r=${r%/}; c=$(du -sb "$r/checkpoints" 2>/dev/null | cut -f1); e=$(du -sb "$r/exports" 2>/dev/null | cut -f1)
  t=$(du -sb "$r" | cut -f1)
  printf '  %-40s ckpt %6.1f  exports %6.1f  rest %6.2f\n' "$r" "$(echo "${c:-0}/1e9" | bc -l)" \
    "$(echo "${e:-0}/1e9" | bc -l)" "$(echo "($t-${c:-0}-${e:-0})/1e9" | bc -l)"
done
echo "## checkpoints (step, kind, size)"
for c in runs/*/checkpoints/step_*; do
  [[ -d $c ]] || continue
  k=$(python3 -c "import json; s=json.load(open('$c/state.json')); print(s.get('step'), 'milestone' if s.get('milestone') else 'rolling')" 2>/dev/null || echo "? ?")
  printf '  %-60s %-18s %s\n' "$c" "$k" "$(du -sh "$c" | cut -f1)"
done
EOF
} 2>&1 | tee "$OUT"
echo "-> $OUT"
