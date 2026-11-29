#!/usr/bin/env bash
# Delete VMs (and optionally the shared filesystem). Fetch what you need first (fetch.sh)!
#   cloud/nebius/teardown.sh vm1 vm2 ...            delete these VMs (boot disks go with them)
#   cloud/nebius/teardown.sh --filesystem           delete the shared filesystem (ALL runs/checkpoints/data on it)
source "$(dirname "$0")/lib.sh"
if [[ ${1:-} == --filesystem ]]; then
  confirm "PERMANENTLY delete filesystem $FS_NAME ($FS_ID) with every run, checkpoint and dataset on it?" || exit 1
  confirm "Really? This cannot be undone." || exit 1
  run nebius compute filesystem delete --id "$FS_ID"
  exit 0
fi
for vm in "$@"; do
  id=$(vm_id "$vm"); [[ -n $id ]] || { log "$vm not found"; continue; }
  confirm "Delete VM $vm ($id) and its boot disk?" && run nebius compute instance delete --id "$id"
done
