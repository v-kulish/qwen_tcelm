#!/usr/bin/env bash
# Upload the swe_llm release to the VM's private shared filesystem (swe integration §2; addendum §1.5). Data goes only
# to /mnt/tcelm (private), never to git (owner, D-077).
#   scripts/swe_upload.sh <vm> repo|lexicons|evalsets <tok...>|sag|bundle|link|verify-bundle [--streams N]
# - repo:      swe_llm at tag swe-data-v1 (git archive; the tagged tree only) -> /mnt/tcelm/swe_llm
# - lexicons:  B's three tokb_lexicon.pkl (gitignored in swe_llm; sha256 in TOKENIZERS.json, checked on the VM)
# - evalsets:  frozen/eval/<tok>/ for the named tokenizers (local-only val/test sets)
# - sag:       data/sag/ (the SAG slice; D-047, confirmed by the owner 2026-12-07; full runs only)
# - bundle:    frozen/bundle/ (29.3 GB, 1,446 shards), one file per transfer, N parallel ssh streams, resumable
# - link:      /mnt/tcelm/repo/data/swe -> /mnt/tcelm/swe_llm (what the swe configs read)
# - verify-bundle: sha256sum -c of every bundle shard on the VM against frozen/checksums/bundle.sha256
set -uo pipefail
cd "$(dirname "$0")/.."
export PATH=$HOME/.nebius/bin:$PATH
source cloud/nebius/lib.sh
VM=${1:?vm}; WHAT=${2:?what}; shift 2
N=${SWE_UPLOAD_STREAMS:-16}
ARGS=()
while (( $# )); do case $1 in --streams) N=$2; shift 2;; *) ARGS+=("$1"); shift;; esac; done
SRC=$HOME/swe_llm; DST=/mnt/tcelm/swe_llm
IP=$(vm_ip "$VM"); [[ -n $IP ]] || { echo "no IP for $VM (running?)"; exit 1; }
RSH="ssh ${SSH_OPTS[*]}"
put(){ rsync -a --partial --inplace -e "$RSH" "$@"; }
case $WHAT in
  repo)
    git -C "$SRC" rev-parse swe-data-v1 >/dev/null || exit 1
    git -C "$SRC" archive --format=tar swe-data-v1 | vm_ssh "$VM" "mkdir -p $DST && tar -x -C $DST && ls $DST"
    vm_ssh "$VM" "echo $(git -C "$SRC" rev-parse swe-data-v1) > $DST/RELEASE_COMMIT" ;;
  lexicons)
    for t in B_128k B_64k Bcap_128k; do
      put "$SRC/frozen/tokenizers/$t/tokb_lexicon.pkl" "$SSH_USER@$IP:$DST/frozen/tokenizers/$t/" || exit 1
    done
    vm_ssh "$VM" "cd $DST && python3 -c \"
import json, hashlib
T = json.load(open('frozen/tokenizers/TOKENIZERS.json'))['tokenizers']
for t in ['B_128k', 'B_64k', 'Bcap_128k']:
    h = hashlib.sha256(open(f'frozen/tokenizers/{t}/tokb_lexicon.pkl', 'rb').read()).hexdigest()
    print(t, 'OK' if h == T[t]['files_sha256']['tokb_lexicon.pkl'] else 'MISMATCH')\"" ;;
  evalsets)
    for t in "${ARGS[@]}"; do put "$SRC/frozen/eval/$t" "$SSH_USER@$IP:$DST/frozen/eval/" || exit 1; done ;;
  sag)
    put "$SRC/data/sag" "$SSH_USER@$IP:$DST/data/" ;;
  bundle)
    vm_ssh "$VM" "mkdir -p $DST/frozen/bundle"
    put "$SRC/frozen/bundle/MANIFEST.json" "$SSH_USER@$IP:$DST/frozen/bundle/"
    ls "$SRC/frozen/bundle" | grep '\.parquet$' | \
      xargs -P "$N" -I{} rsync -a --partial --inplace -e "$RSH" "$SRC/frozen/bundle/{}" "$SSH_USER@$IP:$DST/frozen/bundle/{}"
    echo "bundle upload pass finished (re-run to resume; then verify-bundle)" ;;
  verify-bundle)
    vm_ssh "$VM" "cd $DST/frozen/bundle && sha256sum -c --quiet ../checksums/bundle.sha256 && echo BUNDLE OK" ;;
  link)
    vm_ssh "$VM" "ln -sfn $DST /mnt/tcelm/repo/data/swe && ls -la /mnt/tcelm/repo/data/swe" ;;
  *) echo "unknown: $WHAT"; exit 2 ;;
esac
