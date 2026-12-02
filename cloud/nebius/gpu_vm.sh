#!/usr/bin/env bash
# Preemptible GPU VMs, one job per VM (the job restarts itself after every preemption).
#   cloud/nebius/gpu_vm.sh create <vm> <8|1> <config.yaml> <run_name> [--resume-from <ckpt>] [--preflight] [-- overrides...]
#   cloud/nebius/gpu_vm.sh set-job <vm> <config.yaml> <run_name> [--resume-from <ckpt>] [-- overrides...]
#   cloud/nebius/gpu_vm.sh set-queue <vm> <queue_file> [-- overrides...]   # jobs one after another (run_job.sh)
#   cloud/nebius/gpu_vm.sh status <vm> | logs <vm> | ssh <vm> | stop <vm> | start <vm> | delete <vm>
# Examples:
#   cloud/nebius/gpu_vm.sh create tcelm-pf 8 configs/train/baseline_s1.yaml baseline_s1 --preflight
#   cloud/nebius/gpu_vm.sh set-job tcelm-pf configs/train/baseline_s1.yaml baseline_s1
#   cloud/nebius/gpu_vm.sh create tcelm-sw1 1 configs/train/sweep/lr_1e-3.yaml sweep_lr1e-3
#   cloud/nebius/gpu_vm.sh set-queue tcelm-a configs/queues/lr_sweep.queue    # the queue file must be synced
source "$(dirname "$0")/lib.sh"
cmd=${1:?command}; VM=${2:?vm name}; shift 2
STATE_FILE="${STATE_DIR:?}/${VM:?}.env"
DONE_FILE="${STATE_DIR:?}/${VM:?}.done"
parse_job(){ # <config> <run> [--resume-from X] [--preflight] [-- overrides]
  JOB_CONFIG=${1:?config}; JOB_RUN=${2:?run name}; shift 2
  JOB_RESUME_FROM=""; JOB_KIND=train; local extra=()
  while [[ $# -gt 0 ]]; do case $1 in
    --resume-from) JOB_RESUME_FROM=$2; shift 2 ;;
    --preflight) JOB_KIND=preflight; shift ;;
    --) shift; extra=("$@"); break ;;
    *) die "unknown option $1" ;;
  esac; done
  JOB_ARGS="$JOB_DEFAULT_ARGS ${extra[*]:-}"
  [[ -f $REPO_DIR/$JOB_CONFIG ]] || die "no such config $JOB_CONFIG"
}
case $cmd in
  create)
    N=${1:?gpus 8|1}; shift
    PRESET=$GPU_PRESET_8; [[ $N == 1 ]] && PRESET=$GPU_PRESET_1
    parse_job "$@"
    [[ -n ${FS_ID:-} ]] || die "FS_ID empty: run setup.sh and prep.sh first"
    [[ -z $(vm_id "$VM") ]] || die "$VM already exists (use set-job / delete)"
    PRICE=(--follows-spot-price); [[ $SPOT_PRICING == policy ]] && PRICE=(--spot-pricing-policy-id "$SPOT_POLICY_ID")
    confirm "Create PREEMPTIBLE VM $VM ($GPU_PLATFORM $PRESET, spot=$SPOT_PRICING) running $JOB_KIND:$JOB_RUN?" || exit 1
    USER_DATA=$(render_cloud_init "$NEB_DIR/templates/cloud-init-train.yaml")
    run nebius compute instance create --parent-id "$PROJECT_ID" --name "$VM" --hostname "$VM" \
      --resources-platform "$GPU_PLATFORM" --resources-preset "$PRESET" \
      --boot-disk-managed-disk-name "$VM-boot" --boot-disk-managed-disk-type network_ssd \
      --boot-disk-managed-disk-size-gibibytes "$BOOT_DISK_GIB" --boot-disk-managed-disk-block-size-bytes 4096 \
      --boot-disk-managed-disk-source-image-family-image-family "$GPU_IMAGE_FAMILY" --boot-disk-attach-mode READ_WRITE \
      --filesystems "$(fs_json)" --network-interfaces "$(nic_json)" --cloud-init-user-data "$USER_DATA" \
      --recovery-policy fail --preemptible-on-preemption stop "${PRICE[@]}"
    printf 'VM=%s\nJOB_RUN=%s\nJOB_KIND=%s\n' "$VM" "$JOB_RUN" "$JOB_KIND" > "$STATE_FILE"
    log "created; watch it with: cloud/nebius/watchdog.sh $VM" ;;
  set-job)
    parse_job "$@"
    wait_ssh "$VM"
    vm_ssh "$VM" "sudo tee /etc/tcelm/job.env >/dev/null <<JOB
JOB_KIND=\"$JOB_KIND\"
JOB_CONFIG=\"$JOB_CONFIG\"
JOB_RUN=\"$JOB_RUN\"
JOB_ARGS=\"$JOB_ARGS\"
JOB_RESUME_FROM=\"$JOB_RESUME_FROM\"
JOB
sudo systemctl reset-failed tcelm-job.service; sudo systemctl restart tcelm-job.service"
    printf 'VM=%s\nJOB_RUN=%s\nJOB_KIND=%s\n' "$VM" "$JOB_RUN" "$JOB_KIND" > "$STATE_FILE"
    [[ -e $DONE_FILE ]] && mv -f "$DONE_FILE" "$DONE_FILE.prev"
    log "job set to $JOB_KIND:$JOB_RUN" ;;
  set-queue)
    JOB_QUEUE=${1:?queue file (repo-relative, e.g. configs/queues/lr_sweep.queue)}; shift
    [[ -f $REPO_DIR/$JOB_QUEUE ]] || die "no such queue file $JOB_QUEUE"
    extra=(); [[ ${1:-} == -- ]] && { shift; extra=("$@"); }
    JOB_KIND=queue; JOB_RUN=$(basename "$JOB_QUEUE" .queue); JOB_ARGS="$JOB_DEFAULT_ARGS ${extra[*]:-}"
    while read -r cfg run rest; do
      [[ -z $cfg || $cfg == \#* ]] && continue
      if [[ $cfg == @cmd ]]; then  # "@cmd <name> <script> [args]": the script must exist in the repo
        [[ -f $REPO_DIR/${rest%% *} ]] || die "queue entry cmd:$run: no such script ${rest%% *}"; continue
      fi
      [[ -f $REPO_DIR/$cfg ]] || die "queue entry $run: no such config $cfg"
    done < "$REPO_DIR/$JOB_QUEUE"
    wait_ssh "$VM"
    vm_ssh "$VM" "cmp -s /mnt/tcelm/repo/$JOB_QUEUE -" < "$REPO_DIR/$JOB_QUEUE" \
      || die "$JOB_QUEUE on the VM differs from this checkout: run cloud/nebius/prep.sh sync-code first (PREP_VM=$VM)"
    vm_ssh "$VM" "sudo tee /etc/tcelm/job.env >/dev/null <<JOB
JOB_KIND=\"queue\"
JOB_CONFIG=\"\"
JOB_RUN=\"$JOB_RUN\"
JOB_QUEUE=\"$JOB_QUEUE\"
JOB_ARGS=\"$JOB_ARGS\"
JOB_RESUME_FROM=\"\"
JOB
sudo systemctl reset-failed tcelm-job.service; sudo systemctl restart tcelm-job.service"
    printf 'VM=%s\nJOB_RUN=%s\nJOB_KIND=%s\nJOB_QUEUE=%s\n' "$VM" "$JOB_RUN" "$JOB_KIND" "$JOB_QUEUE" > "$STATE_FILE"
    [[ -e $DONE_FILE ]] && mv -f "$DONE_FILE" "$DONE_FILE.prev"
    log "job set to queue:$JOB_RUN ($(grep -cv '^\s*\(#\|$\)' "$REPO_DIR/$JOB_QUEUE") jobs)" ;;
  status) vm_json "$VM" | jq '{name: .metadata.name, id: .metadata.id, state: .status.state,
            ip: .status.network_interfaces[0].public_ip_address.address, preset: .spec.resources.preset}' ;;
  logs)   vm_ssh "$VM" 'journalctl -u tcelm-job.service -n 60 --no-pager' ;;
  ssh)    exec ssh "${SSH_OPTS[@]}" -o BatchMode=no "$SSH_USER@$(vm_ip "$VM")" ;;
  stop)   run nebius compute instance stop --id "$(vm_id "$VM")" ;;
  start)  run nebius compute instance start --id "$(vm_id "$VM")" ;;
  delete) if confirm "DELETE $VM and its boot disk (the shared filesystem with all runs is kept)?"; then
            run nebius compute instance delete --id "$(vm_id "$VM")"
            [[ -e $STATE_FILE ]] && mv -f "$STATE_FILE" "$STATE_FILE.deleted"
          fi ;;
  *) die "unknown command $cmd" ;;
esac
