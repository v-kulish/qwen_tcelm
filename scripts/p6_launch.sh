#!/usr/bin/env bash
# Launch P6 (TASK_P6_E1 §3) on tcelm-a. Needs a signed-in nebius CLI (or NEB_PROFILE with a service account).
#   scripts/p6_launch.sh [--dry-run]      start the VM, sync the code and val_fwe_clean, check the VM's data and
#                                         venv, freeze the VM environment, back up git, then set the P6 queue
# On boot the VM's job service still has the finished seed-0 queue, which exits at once, so nothing trains
# before `set-queue`. Start the watchdog afterwards: cloud/nebius/state/watchdog_p6.sh (in tmux).
set -euo pipefail
cd "$(dirname "$0")/.."
source cloud/nebius/lib.sh
VM=tcelm-a; DRY=${1:-}
[[ -z $(git status --porcelain -- src scripts configs cloud tests) ]] || die "commit the code first (runs record the commit)"
st=$(vm_state "$VM"); log "$VM is ${st:-UNKNOWN}"
[[ $st == RUNNING ]] || cloud/nebius/gpu_vm.sh start "$VM"
wait_ssh "$VM"
PREP_VM=$VM cloud/nebius/prep.sh sync-code
ip=$(vm_ip "$VM")
rsync -a -e "ssh ${SSH_OPTS[*]}" data/val/val_fwe_clean.bin data/val/val_fwe_clean.idx.npz data/val/overlap_full.npz \
  "$SSH_USER@$ip:/mnt/tcelm/repo/data/val/"
vm_ssh "$VM" 'set -e; cd /mnt/tcelm/repo
  for f in data/unigram_counts.npz data/val/val_long.bin data/val/val_fwe_small.bin data/val/val_fwe_clean.bin \
           runs/baseline_s0/checkpoints/step_001907/COMPLETE runs/baseline_s0/checkpoints/step_003815/COMPLETE; do
    test -e "$f" || { echo "MISSING on the VM: $f"; exit 1; }; done
  sha256sum data/val/val_fwe_clean.bin
  /mnt/tcelm/venv/bin/python -c "import lm_eval, transformers, safetensors; print(\"lm_eval\", lm_eval.__version__)"
  /mnt/tcelm/venv/bin/python scripts/env_freeze.py --out runs/_env
  echo "VM repo at $(git rev-parse --short HEAD), dirty files: $(git status --porcelain | wc -l)"
  systemctl is-active tcelm-job.service || true; df -h /mnt/tcelm | tail -1'
scripts/git_backup.sh --vm "$VM"
[[ $DRY == --dry-run ]] && { log "dry run: queue not set"; exit 0; }
cloud/nebius/gpu_vm.sh set-queue "$VM" configs/queues/p6.queue
log "P6 queue set on $VM; now start the watchdog (cloud/nebius/state/watchdog_p6.sh) and the progress view"
