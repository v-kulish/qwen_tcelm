#!/usr/bin/env bash
# One command on every platform (DGX Spark: single process; multi-GPU: torchrun + DDP).
#   scripts/launch.sh <config.yaml> [--resume <checkpoint_dir>|auto] [key=value ...]
# Examples:
#   scripts/launch.sh configs/train/baseline.yaml                       # fresh run
#   scripts/launch.sh configs/train/baseline.yaml --resume auto         # resume latest ckpt of that run
#   scripts/launch.sh configs/train/branches/decay_2p5B.yaml --resume runs/baseline_s0/checkpoints/step_001907
# Env: NGPU (default: all visible GPUs), PYTHON (default: .venv/bin/python if present, else python)
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $# -ge 1 ]] || { sed -n '2,9p' "$0"; exit 1; }
CONFIG=$1; shift
ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --resume) ARGS+=("run.resume=$2"); shift 2 ;;
    *) ARGS+=("$1"); shift ;;
  esac
done
if [[ -z "${PYTHON:-}" ]]; then
  if [[ -x .venv/bin/python && -z "${IN_CONTAINER:-}" ]]; then PYTHON=.venv/bin/python; else PYTHON=python; fi
fi
NGPU=${NGPU:-$(nvidia-smi -L | wc -l)}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export TCELM_IMAGE_DIGEST=${TCELM_IMAGE_DIGEST:-$(cat /etc/tcelm_image_tag 2>/dev/null || echo "none (venv: requirements.lock)")}
mkdir -p runs/_logs
LOG=runs/_logs/$(basename "$CONFIG" .yaml)_$(date +%Y%m%d_%H%M%S).log
echo "[launch] $(hostname) NGPU=$NGPU python=$PYTHON config=$CONFIG args=${ARGS[*]:-} log=$LOG"
# Log to the console and $LOG. tee ignores SIGTERM/SIGINT so that on preemption (systemd sends SIGTERM to every
# process of the job) the logger survives until the trainer has written its stop checkpoint and exited (code 75).
exec > >(trap '' TERM INT; exec tee -a "$LOG") 2>&1
if [[ "$NGPU" -gt 1 ]]; then
  exec "$PYTHON" -m torch.distributed.run --standalone --nproc_per_node="$NGPU" \
       -m tcelm.train.trainer --config "$CONFIG" "${ARGS[@]}"
else
  exec "$PYTHON" -m tcelm.train.trainer --config "$CONFIG" "${ARGS[@]}"
fi
