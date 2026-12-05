#!/usr/bin/env bash
# Parallel chunked copy of one file from a VM, verified by sha256. The H100 -> Spark link can be limited per connection
# (2026-12-05: ~60-70 KB/s per SSH stream), so 16 streams copy a 950 MB export in ~20 min (D-062 Q10).
#   scripts/pfetch.sh <vm> <remote absolute path> <local path>      exit 0 = copied and verified
set -uo pipefail
cd "$(dirname "$0")/.."
source cloud/nebius/lib.sh >/dev/null 2>&1; set +e +o pipefail
VM=$1; SRC=$2; DST=$3; N=${PFETCH_STREAMS:-16}
W=$(dirname "$DST")/.pfetch_$(basename "$DST"); mkdir -p "$W"
read -r size mtime < <(vm_ssh "$VM" "stat -c '%s %Y' '$SRC'")
[[ -n ${size:-} ]] || { echo "[pfetch] cannot stat $SRC on $VM"; exit 1; }
ch=$(( (size + N * 1048576 - 1) / (N * 1048576) ))   # MiB per chunk
echo "[pfetch] $SRC: $size bytes, $N chunks of $ch MiB"
for i in $(seq 0 $((N - 1))); do
  ( for try in 1 2 3; do
      vm_ssh "$VM" "dd if='$SRC' bs=1M skip=$((i * ch)) count=$ch status=none" > "$W/c$i" && break; sleep 5
    done ) &
done
wait
cat $(for i in $(seq 0 $((N - 1))); do echo "$W/c$i"; done) > "$W/all"
lsum=$(sha256sum "$W/all" | cut -d' ' -f1); rsum=$(vm_ssh "$VM" "sha256sum '$SRC'" | cut -d' ' -f1)
if [[ $lsum == "$rsum" && $(stat -c %s "$W/all") == "$size" ]]; then
  mv "$W/all" "$DST"; chmod 600 "$DST"; touch -d "@$mtime" "$DST"; rm -rf "$W"; echo "[pfetch] OK $DST (sha256 $lsum)"
else
  echo "[pfetch] MISMATCH for $DST (local $lsum, remote $rsum); chunks kept in $W"; exit 1
fi
