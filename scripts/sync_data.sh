#!/usr/bin/env bash
# Upload/download the prepared data to/from object storage with rclone, then verify the stream hash.
#   TCELM_REMOTE=s3:my-bucket/tcelm scripts/sync_data.sh up
#   TCELM_REMOTE=s3:my-bucket/tcelm scripts/sync_data.sh down
# Configure the remote first (`rclone config`); credentials stay in rclone's config, never in this repo.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${TCELM_REMOTE:?set TCELM_REMOTE (rclone remote:path)}"
DIR=${1:?up|down}
OPTS=(--transfers 8 --checkers 16 --checksum --progress)
PY=${PYTHON:-$([[ -x .venv/bin/python ]] && echo .venv/bin/python || echo python)}
if [[ $DIR == up ]]; then
  $PY -m tcelm.data.verify --quick
  rclone copy data/train "$TCELM_REMOTE/data/train" "${OPTS[@]}"
  rclone copy data/val "$TCELM_REMOTE/data/val" "${OPTS[@]}"
  rclone copy data/manifest.json "$TCELM_REMOTE/data/" "${OPTS[@]}"
  rclone copy data/unigram_counts.npz "$TCELM_REMOTE/data/" "${OPTS[@]}"
elif [[ $DIR == down ]]; then
  mkdir -p data
  rclone copy "$TCELM_REMOTE/data/manifest.json" data/ "${OPTS[@]}"
  rclone copy "$TCELM_REMOTE/data/unigram_counts.npz" data/ "${OPTS[@]}"
  rclone copy "$TCELM_REMOTE/data/train" data/train "${OPTS[@]}"
  rclone copy "$TCELM_REMOTE/data/val" data/val "${OPTS[@]}"
  $PY -m tcelm.data.verify      # full sha256 of every shard vs data/manifest.json (fails loudly)
else
  echo "usage: $0 up|down"; exit 1
fi
