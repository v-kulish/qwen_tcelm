#!/usr/bin/env bash
# Berzelius Hopper SLURM launcher for Phase 1B (1x, 2x, 4x, or 8x H200 141GB).
# Note: On Berzelius, do NOT set --cpus-per-task or --mem; --gpus=<n> automatically
# allocates 14 CPU cores and 256 GB RAM per GPU.
#
# Submit examples:
#   sbatch --gpus=1 --time=12:00:00 --job-name=p1-b1-s0 \
#     scripts/naiss/hopper_submit.sbatch configs/train/phase1/naiss_280m_6b_b1.yaml data.micro_batch_seqs=16
#   sbatch --gpus=2 --time=06:30:00 --job-name=p1-b1-s0 \
#     scripts/naiss/hopper_submit.sbatch configs/train/phase1/naiss_280m_6b_b1.yaml data.micro_batch_seqs=16
#
#SBATCH --job-name=tcelm-h200
#SBATCH --account=berzelius-2026-377
#SBATCH --gpus=1
#SBATCH --time=12:00:00
#SBATCH --signal=B:TERM@180
#SBATCH --requeue
#SBATCH --output=/proj/sellma/users/x_vadku/logs/slurm_%j_%x.out
#SBATCH --error=/proj/sellma/users/x_vadku/logs/slurm_%j_%x.err

set -euo pipefail

SELLMA_USER_DIR="${SELLMA_USER_DIR:-/proj/sellma/users/x_vadku}"
if [[ -f "$SELLMA_USER_DIR/env.sh" ]]; then
  source "$SELLMA_USER_DIR/env.sh"
fi

REPO="${TCELM_REPO:-$SELLMA_USER_DIR/pretrain1}"
RUNS_DIR="${TCELM_RUNS_DIR:-$SELLMA_USER_DIR/runs}"
EVAL_DIR="${TCELM_EVAL_DIR:-$RUNS_DIR/reports_naiss_phase1}"
PYTHON="${PYTHON:-$REPO/.venv/bin/python}"

cd "$REPO"

[[ $# -ge 1 ]] || { echo "Usage: $0 <config.yaml> [--resume <dir>|auto] [overrides...]" >&2; exit 2; }
CONFIG=$1; shift
RAW_ARGS=("$@")

# Ensure clean git tree for reproducible NAISS runs (M23)
if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
  echo "[hopper] ERROR: tracked files are dirty. Commit cleanly before submitting." >&2
  git status --short >&2
  exit 3
fi

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_MODE=offline
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export NCCL_ASYNC_ERROR_HANDLING=1
# Isolate Triton & TorchInductor caches to node-local /tmp so concurrent jobs never hit NFS stale handles
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/triton_cache_${USER}_${SLURM_JOB_ID:-local}}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/tmp/inductor_cache_${USER}_${SLURM_JOB_ID:-local}}"
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"

# Translate --resume <val> to run.resume=<val> and force run.out_dir into project runs dir unless overridden
TRAIN_ARGS=()
HAS_OUTDIR=0
HAS_RESUME=0
i=0
while [[ $i -lt ${#RAW_ARGS[@]} ]]; do
  arg="${RAW_ARGS[$i]}"
  if [[ "$arg" == "--resume" ]]; then
    i=$((i + 1))
    TRAIN_ARGS+=("run.resume=${RAW_ARGS[$i]}")
    HAS_RESUME=1
  else
    [[ "$arg" == run.out_dir=* ]] && HAS_OUTDIR=1
    [[ "$arg" == run.resume=* ]] && HAS_RESUME=1
    TRAIN_ARGS+=("$arg")
  fi
  i=$((i + 1))
done
if [[ "$HAS_OUTDIR" -eq 0 ]]; then
  TRAIN_ARGS=("run.out_dir=$RUNS_DIR" "${TRAIN_ARGS[@]}")
fi

RUN_DIR=$("$PYTHON" -c "
import sys
from tcelm.config import load_config
cfg = load_config(sys.argv[1], sys.argv[2:])
print(f'{cfg.run.out_dir}/{cfg.run.name}')
" "$CONFIG" "${TRAIN_ARGS[@]}")

# Auto-resume on SLURM requeue if checkpoints already exist for this run
if [[ "$HAS_RESUME" -eq 0 && -d "${RUN_DIR}/checkpoints" ]] && ls "${RUN_DIR}"/checkpoints/step_* >/dev/null 2>&1; then
  echo "[hopper] Existing checkpoints detected in ${RUN_DIR}/checkpoints -> enabling run.resume=auto"
  TRAIN_ARGS+=("run.resume=auto")
fi

NGPU="${NGPU:-$(nvidia-smi -L | wc -l)}"
echo "[hopper] host=$(hostname) job=${SLURM_JOB_ID:-local} NGPU=$NGPU git=$(git rev-parse --short HEAD) config=$CONFIG run_dir=$RUN_DIR"
echo "[hopper] args=${TRAIN_ARGS[*]}"

set +e
if [[ "$NGPU" -gt 1 ]]; then
  "$PYTHON" -m torch.distributed.run --standalone --nproc_per_node="$NGPU" \
    -m tcelm.train.trainer --config "$CONFIG" "${TRAIN_ARGS[@]}"
  RC=$?
else
  "$PYTHON" -m tcelm.train.trainer --config "$CONFIG" "${TRAIN_ARGS[@]}"
  RC=$?
fi
set -e

if [[ "$RC" -eq 75 ]]; then
  echo "[hopper] Preemption stop checkpoint written (exit 75). Requeuing job ${SLURM_JOB_ID:-none}."
  [[ -n "${SLURM_JOB_ID:-}" ]] && scontrol requeue "$SLURM_JOB_ID"
  exit 0
fi
if [[ "$RC" -ne 0 ]]; then
  echo "[hopper] Training failed with exit code $RC" >&2
  exit "$RC"
fi

# Post-run mandatory automated evaluation & M14 export reload verification on GPU 0
EXPORT_DIR=$(ls -dt "${RUN_DIR}"/exports/final_* 2>/dev/null | head -n 1 || true)
CKPT_DIR=$(ls -dt "${RUN_DIR}"/checkpoints/step_* 2>/dev/null | head -n 1 || true)
TAG=$(basename "$RUN_DIR")

if [[ -n "$EXPORT_DIR" ]]; then
  mkdir -p "$EVAL_DIR"
  echo "[hopper] Running M14 reload + docval + copy_lookup on $EXPORT_DIR"
  RELOAD_OK=0
  if [[ -n "$CKPT_DIR" ]]; then
    if CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/phase1/verify_tier_a.py --mode reload \
        --ckpt "$CKPT_DIR" --export "$EXPORT_DIR" \
        --out "${EVAL_DIR}/reload_${TAG}.json"; then
      RELOAD_OK=1
    fi
  fi
  CUDA_VISIBLE_DEVICES=0 "$PYTHON" -m tcelm.eval.run docval --exact-bytes \
    --ckpt "$EXPORT_DIR" --sets val_fwe val_web_raw val_cosmo \
    --out "${EVAL_DIR}/docval_${TAG}.json"
  CUDA_VISIBLE_DEVICES=0 "$PYTHON" -m tcelm.eval.copy_lookup \
    --ckpt "$EXPORT_DIR" --sets val_fwe val_web_raw --kv-prompts 64 --bench-latency \
    --out "${EVAL_DIR}/copylookup_${TAG}.json"

  # Prune non-milestone checkpoints after M14 reload passes to preserve /proj/sellma quota
  if [[ "$RELOAD_OK" -eq 1 && -d "${RUN_DIR}/checkpoints" ]]; then
    MILESTONES=$("$PYTHON" -c "
import sys
from tcelm.config import load_config
cfg = load_config(sys.argv[1], sys.argv[2:])
print(' '.join(f'step_{int(m):06d}' for m in cfg.train.ckpt_milestones))
" "$CONFIG" "${TRAIN_ARGS[@]}")
    for d in "${RUN_DIR}"/checkpoints/step_*; do
      [[ -d "$d" ]] || continue
      bn=$(basename "$d")
      keep=0
      for m in $MILESTONES; do
        [[ "$bn" == "$m" ]] && keep=1
      done
      if [[ "$keep" -eq 0 ]]; then
        echo "[hopper] Pruning non-milestone checkpoint $d"
        rm -rf "$d"
      else
        echo "[hopper] Keeping milestone checkpoint $d"
      fi
    done
  fi
  echo "[hopper] Completed all post-run evaluations for $TAG."
fi
