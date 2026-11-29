#!/usr/bin/env bash
# One-time project setup: checks CLI/profile, shows GPU capacity, quotas and the current spot price,
# and creates the shared filesystem. Safe to re-run.   DRY_RUN=1 cloud/nebius/setup.sh  prints only.
source "$(dirname "$0")/lib.sh"
need ssh; [[ -f $SSH_KEY.pub ]] || die "no SSH key at $SSH_KEY(.pub): ssh-keygen -t ed25519 -f $SSH_KEY"
[[ -n $PROJECT_ID ]] || die "set PROJECT_ID in config.env"
log "nebius CLI: $(nebius version 2>/dev/null || echo '?')  profile parent: $(nebius config get parent-id 2>/dev/null || echo '?')"
log "subnet: $(subnet_id)"

log "== platforms allowed for preemptible VMs"
nebius compute platform list --parent-id "$PROJECT_ID" --format json 2>/dev/null \
  | jq -r '.items[]? | select(.spec.allowed_for_preemptibles == true or .status.allowed_for_preemptibles == true)
           | .metadata.name' || true

if [[ -n ${TENANT_ID:-} ]]; then
  log "== capacity advisor ($GPU_PLATFORM, preemptible, region $REGION)"
  nebius capacity resource-advice list --parent-id "$TENANT_ID" --format json 2>/dev/null \
    | jq -r --arg p "$GPU_PLATFORM" --arg r "$REGION" '.items[]? | select(.spec.compute_instance.platform == $p and .spec.region == $r)
        | "\(.spec.compute_instance.preset.name // .spec.preset.name): preemptible available=\(.status.preemptible.available) level=\(.status.preemptible.availability_level)"' || true
fi

log "== quotas ($REGION)"
for q in compute.instance.preemptible.count compute.instance.gpu.h100 compute.instance.gpu.h200 compute.filesystem.size.network-ssd; do
  printf '  %-40s ' "$q"
  nebius quotas quota-allowance get-by-name --parent-id "$PROJECT_ID" --region "$REGION" --name "$q" --format json 2>/dev/null \
    | jq -c '{limit: .spec.limit, usage: .status.usage}' 2>/dev/null || echo "?"
done

log "== current spot price (USD/hour) for one VM of each preset"
for preset in "$GPU_PRESET_1" "$GPU_PRESET_8"; do
  printf '  %-24s ' "$preset"
  nebius billing v1alpha1 calculator estimate --resource-spec-compute-instance-spec-parent-id "$PROJECT_ID" \
    --resource-spec-compute-instance-spec-resources-platform "$GPU_PLATFORM" \
    --resource-spec-compute-instance-spec-resources-preset "$preset" \
    --resource-spec-compute-instance-spec-preemptible-on-preemption STOP --format json 2>/dev/null \
    | jq -r '.hourly_cost.general.total.cost // "?"' || echo "?"
done

if [[ -z ${FS_ID:-} ]]; then
  existing=$(nebius compute filesystem get-by-name --parent-id "$PROJECT_ID" --name "$FS_NAME" --format json 2>/dev/null | jq -r '.metadata.id // empty' || true)
  if [[ -n $existing ]]; then
    FS_ID=$existing; log "found existing filesystem $FS_NAME = $FS_ID"
  elif confirm "Create shared filesystem $FS_NAME (${FS_SIZE_GIB} GiB network_ssd, ~\$$(( FS_SIZE_GIB * 8 / 100 ))/month)?"; then
    FS_ID=$(run nebius compute filesystem create --parent-id "$PROJECT_ID" --name "$FS_NAME" --type network_ssd \
      --size-gibibytes "$FS_SIZE_GIB" --block-size-bytes 4096 --format jsonpath='{.metadata.id}')
  fi
  [[ -n ${FS_ID:-} && $DRY_RUN != 1 ]] && sed -i "s/^FS_ID=.*/FS_ID=\"$FS_ID\"/" "$NEB_DIR/config.env" && log "FS_ID=$FS_ID written to config.env"
fi
log "setup done. Next: cloud/nebius/prep.sh"
