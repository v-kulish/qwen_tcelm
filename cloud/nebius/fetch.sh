#!/usr/bin/env bash
# Copy run results from the shared filesystem (via any running VM that mounts it) to this machine.
#   cloud/nebius/fetch.sh <vm> <run_name> [--checkpoints]
# Default: metrics, configs, env records, logs, HF exports and DONE (small). --checkpoints also copies
# the full checkpoints (~5.7 GB each), e.g. to continue a run on the DGX Spark.
source "$(dirname "$0")/lib.sh"
VM=${1:?vm}; RUN=${2:?run name}; CK=${3:-}
ip=$(vm_ip "$VM"); [[ -n $ip ]] || die "$VM has no public IP (is it RUNNING?)"
mkdir -p "$REPO_DIR/runs/$RUN"
EXCL=(--exclude 'checkpoints/'); [[ $CK == --checkpoints ]] && EXCL=()
rsync -a --info=progress2 -e "ssh ${SSH_OPTS[*]}" "${EXCL[@]}" \
  "$SSH_USER@$ip:/mnt/tcelm/repo/runs/$RUN/" "$REPO_DIR/runs/$RUN/"
log "fetched runs/$RUN"
