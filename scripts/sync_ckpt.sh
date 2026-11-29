#!/usr/bin/env bash
# Upload/download checkpoints (~5.7 GB per full checkpoint: fp32 model + AdamW states + RNG).
#   TCELM_REMOTE=s3:my-bucket/tcelm scripts/sync_ckpt.sh up   runs/baseline_s0/checkpoints/step_003815
#   TCELM_REMOTE=s3:my-bucket/tcelm scripts/sync_ckpt.sh down runs/baseline_s0/checkpoints/step_003815
#   TCELM_REMOTE=s3:my-bucket/tcelm scripts/sync_ckpt.sh up-run runs/baseline_s0     # whole run dir
set -euo pipefail
cd "$(dirname "$0")/.."
: "${TCELM_REMOTE:?set TCELM_REMOTE (rclone remote:path)}"
MODE=${1:?up|down|up-run|down-run}; P=${2:?path}
OPTS=(--transfers 8 --checksum --progress)
case $MODE in
  up)       [[ -f $P/COMPLETE ]] || { echo "incomplete checkpoint $P"; exit 1; }
            rclone copy "$P" "$TCELM_REMOTE/$P" "${OPTS[@]}" ;;
  down)     rclone copy "$TCELM_REMOTE/$P" "$P" "${OPTS[@]}"
            [[ -f $P/COMPLETE ]] || { echo "downloaded checkpoint lacks COMPLETE marker"; exit 1; }
            # the run's resolved config must travel with the checkpoint for exports/evals
            rclone copy "$TCELM_REMOTE/$(dirname "$(dirname "$P")")/config.resolved.yaml" "$(dirname "$(dirname "$P")")" "${OPTS[@]}" || true ;;
  up-run)   rclone copy "$P" "$TCELM_REMOTE/$P" "${OPTS[@]}" ;;
  down-run) rclone copy "$TCELM_REMOTE/$P" "$P" "${OPTS[@]}" ;;
  *) echo "usage: $0 up|down|up-run|down-run <path>"; exit 1 ;;
esac
