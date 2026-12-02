#!/usr/bin/env bash
# Prepare the shared filesystem with a CPU VM (regular VM; deleted at the end):
#   repo (rsync of this checkout incl. .git), venv (requirements.lock, x86_64), data (DATA_MODE).
#   cloud/nebius/prep.sh            create VM -> sync -> build -> verify -> ask to delete VM
#   cloud/nebius/prep.sh sync-code  only re-sync the repo (uses the prep VM if it still exists)
source "$(dirname "$0")/lib.sh"
VM=${PREP_VM:-tcelm-prep}
[[ -n ${FS_ID:-} ]] || die "FS_ID empty: run setup.sh first"
sync_code(){  # the repo minus data, runs, venv, local state and large untracked analysis caches (E1)
  log "rsync repo -> $VM:/mnt/tcelm/repo (commit $(git -C "$REPO_DIR" rev-parse --short HEAD), excluding data/runs/.venv)"
  [[ -z $(git -C "$REPO_DIR" status --porcelain) ]] || log "WARNING: working tree has uncommitted changes; runs will record a dirty commit"
  local ip; ip=$(vm_ip "$VM")
  rsync -az --delete -e "ssh ${SSH_OPTS[*]}" --exclude '/data/*' --include '/data/manifest.json' --exclude '/runs/' \
    --exclude '/.venv/' --exclude '/cloud/nebius/config.env' --exclude '/cloud/nebius/state/' --exclude '__pycache__' \
    --exclude '/analysis_cache/' --exclude '/exports/' --exclude '/reports/E1_figs/' --exclude '*.pt' --exclude '*.npy' \
    "$REPO_DIR/" "$SSH_USER@$ip:/mnt/tcelm/repo/"
  rsync -az -e "ssh ${SSH_OPTS[*]}" "$REPO_DIR/data/manifest.json" "$SSH_USER@$ip:/mnt/tcelm/repo/data/"
}
if [[ ${1:-} == sync-code ]]; then wait_ssh "$VM"; sync_code; exit 0; fi

CREATED=0
if [[ -z $(vm_id "$VM") ]]; then
  CREATED=1
  confirm "Create regular CPU VM $VM ($PREP_PLATFORM / $PREP_PRESET, ${PREP_BOOT_DISK_GIB} GiB boot disk)?" || exit 1
  USER_DATA=$(render_cloud_init "$NEB_DIR/templates/cloud-init-prep.yaml")
  run nebius compute instance create --parent-id "$PROJECT_ID" --name "$VM" --hostname "$VM" \
    --resources-platform "$PREP_PLATFORM" --resources-preset "$PREP_PRESET" \
    --boot-disk-managed-disk-name "$VM-boot" --boot-disk-managed-disk-type network_ssd \
    --boot-disk-managed-disk-size-gibibytes "$PREP_BOOT_DISK_GIB" --boot-disk-managed-disk-block-size-bytes 4096 \
    --boot-disk-managed-disk-source-image-family-image-family "$PREP_IMAGE_FAMILY" --boot-disk-attach-mode READ_WRITE \
    --filesystems "$(fs_json)" --network-interfaces "$(nic_json)" --cloud-init-user-data "$USER_DATA"
fi
[[ $DRY_RUN == 1 ]] && exit 0
wait_ssh "$VM"
vm_ssh "$VM" 'mkdir -p /mnt/tcelm/repo /mnt/tcelm/cache && mountpoint -q /mnt/tcelm && df -h /mnt/tcelm'
sync_code
if [[ $DATA_MODE == upload ]]; then
  log "uploading data (train ~21 GB + val) from this machine; this depends on your uplink"
  ip=$(vm_ip "$VM")
  rsync -a --info=progress2 -e "ssh ${SSH_OPTS[*]}" "$REPO_DIR/data/train" "$REPO_DIR/data/val" \
    "$REPO_DIR/data/unigram_counts.npz" "$REPO_DIR/data/manifest.json" "$SSH_USER@$ip:/mnt/tcelm/repo/data/"
fi
log "building venv + data on $VM (rebuild: ~30-60 min)"
vm_ssh "$VM" "cd /mnt/tcelm/repo && DATA_MODE=$DATA_MODE nohup cloud/nebius/remote/prep_env.sh > /mnt/tcelm/prep.log 2>&1; tail -5 /mnt/tcelm/prep.log"
vm_ssh "$VM" 'grep -q PREP_OK /mnt/tcelm/prep.log' || die "prep failed: see /mnt/tcelm/prep.log on the filesystem"
log "filesystem ready."
if [[ $CREATED == 1 ]]; then
  confirm "Delete prep VM $VM now (the filesystem is kept)?" && run nebius compute instance delete --id "$(vm_id "$VM")"
else
  log "keeping $VM (it existed before prep.sh ran; e.g. a GPU VM created in the console)"
fi
