# Shared helpers for the Nebius scripts. Source, don't execute.
set -euo pipefail
NEB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$NEB_DIR/../.." && pwd)"
STATE_DIR="$NEB_DIR/state"; mkdir -p "$STATE_DIR"
[[ -f "$NEB_DIR/config.env" ]] || { echo "missing $NEB_DIR/config.env (copy config.env.example)"; exit 1; }
# shellcheck disable=SC1091
source "$NEB_DIR/config.env"
DRY_RUN=${DRY_RUN:-0}

# Never let the CLI open a browser. With an expired federated login every call opens a new sign-in tab, and the
# watchdog calls it every round (2026-12-01). Calls fail after NEB_AUTH_TIMEOUT instead; the owner signs in by hand
# (`nebius iam whoami`). `nebius` below is this wrapper; `neb_t <secs> ...` is the same with a hard timeout
# (timeout(1) runs the binary, not shell functions).
NEB_BIN=$(command -v nebius || true)
NEB_FLAGS=(--no-browser --auth-timeout "${NEB_AUTH_TIMEOUT:-20s}")
# NEB_PROFILE: a CLI profile to use instead of the default one, e.g. a service-account profile whose
# authorized key does not expire (TASK_P6_E1 §2.1); set it in config.env or the environment.
[[ -n ${NEB_PROFILE:-} ]] && NEB_FLAGS+=(--profile "$NEB_PROFILE")
nebius(){ "${NEB_BIN:?nebius CLI not found}" "${NEB_FLAGS[@]}" "$@"; }
neb_t(){ local t=$1; shift; timeout "$t" "${NEB_BIN:?nebius CLI not found}" "${NEB_FLAGS[@]}" "$@"; }

log(){ echo "[$(date +%H:%M:%S)] $*" >&2; }
die(){ echo "ERROR: $*" >&2; exit 1; }
need(){ command -v "$1" >/dev/null || die "'$1' not found (install it first)"; }

# Run a mutating cloud command (printed; skipped when DRY_RUN=1).
run(){ log "+ $*"; [[ $DRY_RUN == 1 ]] && return 0; "$@"; }

confirm(){ [[ ${YES:-0} == 1 ]] && return 0; read -r -p "$* [y/N] " a; [[ $a == y || $a == Y ]]; }

subnet_id(){
  if [[ -n ${SUBNET_ID:-} ]]; then echo "$SUBNET_ID"; return; fi
  nebius vpc subnet list --parent-id "$PROJECT_ID" --format jsonpath='{.items[0].metadata.id}'
}

vm_json(){ neb_t 45 compute instance get-by-name --parent-id "$PROJECT_ID" --name "$1" --format json 2>/dev/null; }
vm_id(){ vm_json "$1" | jq -r '.metadata.id // empty'; }
# Lifecycle states per docs: Stopped, Starting, Running, Stopping, Deleting, Error (normalized to upper case)
vm_state(){ vm_json "$1" | jq -r '.status.state // "NOT_FOUND"' | tr '[:lower:]' '[:upper:]' | sed 's/^STATE_//'; }
# Public IP; cached per VM so SSH keeps working while the nebius CLI is unavailable (e.g. its login expired).
vm_ip(){
  local ip; ip=$(vm_json "$1" | jq -r '.status.network_interfaces[0].public_ip_address.address // empty | split("/")[0]' 2>/dev/null)
  if [[ -n $ip ]]; then echo "$ip" > "$STATE_DIR/$1.ip"; echo "$ip"
  elif [[ -f $STATE_DIR/$1.ip ]]; then cat "$STATE_DIR/$1.ip"; fi
}

SSH_OPTS=(-i "$SSH_KEY" -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile="$STATE_DIR/known_hosts"
          -o ConnectTimeout=15 -o ServerAliveInterval=30 -o BatchMode=yes)
vm_ssh(){ local vm=$1; shift; local ip; ip=$(vm_ip "$vm"); [[ -n $ip ]] || return 1; ssh "${SSH_OPTS[@]}" "$SSH_USER@$ip" "$@"; }

wait_ssh(){ # wait until the VM is RUNNING, reachable over SSH and cloud-init has finished
  local vm=$1 t=0
  until [[ $(vm_state "$vm") == RUNNING ]] && vm_ssh "$vm" true 2>/dev/null; do
    sleep 15; t=$((t+15)); [[ $t -lt 1800 ]] || die "$vm not reachable after 30 min"
  done
  vm_ssh "$vm" 'cloud-init status --wait >/dev/null 2>&1 || true'
}

# Render a cloud-init template: replaces @VAR@ placeholders with shell variables (plain cloud-config text).
render_cloud_init(){
  local tpl=$1 out
  out=$(cat "$tpl")
  local pub; pub=$(cat "$SSH_KEY.pub")
  out=${out//@SSH_USER@/$SSH_USER}
  out=${out//@SSH_PUBKEY@/$pub}
  for v in JOB_CONFIG JOB_RUN JOB_ARGS JOB_RESUME_FROM JOB_KIND; do out=${out//@$v@/${!v:-}}; done
  printf '%s' "$out"
}

fs_json(){ printf '[{"attach_mode":"READ_WRITE","existing_filesystem":{"id":"%s"},"mount_tag":"tcelm"}]' "$FS_ID"; }
nic_json(){ printf '[{"name":"eth0","subnet_id":"%s","ip_address":{},"public_ip_address":{}}]' "$(subnet_id)"; }

[[ $DRY_RUN == 1 ]] || { [[ -n $NEB_BIN ]] || die "'nebius' not found (install it first)"; need jq; }
