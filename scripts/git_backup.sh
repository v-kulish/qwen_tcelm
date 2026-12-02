#!/usr/bin/env bash
# Bundle all branches and tags (TASK_P6_E1 §2.2, until a private remote exists).
#   scripts/git_backup.sh [--vm <vm>]    writes ~/tcelm_backup/tcelm.bundle (+ a dated copy) and, with --vm,
#                                        copies it to the shared filesystem (/mnt/tcelm/backup/) over SSH
set -euo pipefail
cd "$(dirname "$0")/.."
DST=${TCELM_BACKUP_DIR:-$HOME/tcelm_backup}; mkdir -p "$DST"
B=$DST/tcelm.bundle
git bundle create "$B.tmp" --all 2>/dev/null && git bundle verify -q "$B.tmp" && mv -f "$B.tmp" "$B"
cp -f "$B" "$DST/tcelm_$(date +%Y%m%d).bundle"
echo "bundle: $B ($(du -h "$B" | cut -f1), HEAD $(git rev-parse --short HEAD))"
if [[ ${1:-} == --vm ]]; then
  source cloud/nebius/lib.sh
  VM=${2:?vm}
  vm_ssh "$VM" "mkdir -p /mnt/tcelm/backup && cat > /mnt/tcelm/backup/tcelm.bundle.tmp && mv -f /mnt/tcelm/backup/tcelm.bundle.tmp /mnt/tcelm/backup/tcelm.bundle" < "$B"
  echo "copied to $VM:/mnt/tcelm/backup/tcelm.bundle"
fi
