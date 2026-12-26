#!/usr/bin/env bash
# NAISS SLURM launcher for Phase 1B (280M x 6B, single-node multi-GPU torchrun DDP).
# Compatible with Berzelius (8xA100/H100), Alvis (4xA100/H100), and Dardel/GPU nodes.
#
# Submit example:
#   sbatch --account=NAISS2026-X-XXX --gpus-per-node=8 --time=04:00:00 \
#          scripts/naiss/launch_naiss_phase1.sh configs/train/phase1/naiss_280m_6b_tc_h3.yaml
#
# Resume / seed override example:
#   sbatch --account=NAISS2026-X-XXX --gpus-per-node=4 --time=08:00:00 \
#          scripts/naiss/launch_naiss_phase1.sh configs/train/phase1/naiss_280m_6b_b1.yaml \
#          run.name=naiss_280m_6b_b1_s1 train.init_seed=1
#
#SBATCH --job-name=tcelm-p1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --signal=B:TERM@180
#SBATCH --requeue
#SBATCH --output=runs/_logs/slurm_%j_%x.out
#SBATCH --error=runs/_logs/slurm_%j_%x.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"

[[ $# -ge 1 ]] || { echo "Usage: $0 <config.yaml> [--resume <dir>|auto] [overrides...]" >&2; exit 2; }
CONFIG=$1; shift
EXTRA_ARGS=("$@")

# Ensure clean git tree for reproducible NAISS experiments (M23)
if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
  echo "[naiss] ERROR: tracked files are dirty. Commit cleanly before submitting NAISS runs." >&2
  git status --short >&2
  exit 3
fi

export NGPU=${NGPU:-$(nvidia-smi -L | wc -l)}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export TOKENIZERS_PARALLELISM=false
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}
export NCCL_ASYNC_ERROR_HANDLING=1

PYTHON=${PYTHON:-$( [[ -x .venv/bin/python ]] && echo .venv/bin/python || echo python )}
RUN_NAME=$("$PYTHON" -c "
import sys
from tcelm.config import load_config
overrides = [a for a in sys.argv[2:] if '=' in a]
print(load_config(sys.argv[1], overrides).run.name)
" "$CONFIG" "${EXTRA_ARGS[@]:-}")

# Auto-resume if a prior checkpoint already exists for this run (safe on SLURM --requeue after SIGTERM exit 75)
HAS_RESUME=0
for a in "${EXTRA_ARGS[@]:-}"; do
  [[ "$a" == "--resume" || "$a" == run.resume=* ]] && HAS_RESUME=1
done
if [[ "$HAS_RESUME" -eq 0 && -d "runs/${RUN_NAME}/checkpoints" ]]; then
  echo "[naiss] Existing checkpoints detected in runs/${RUN_NAME}/checkpoints -> enabling --resume auto"
  EXTRA_ARGS=(--resume auto "${EXTRA_ARGS[@]}")
fi

echo "[naiss] host=$(hostname) job=${SLURM_JOB_ID:-local} NGPU=$NGPU config=$CONFIG args=${EXTRA_ARGS[*]:-}"

set +e
scripts/launch.sh "$CONFIG" "${EXTRA_ARGS[@]}"
RC=$?
set -e

if [[ "$RC" -eq 75 ]]; then
  echo "[naiss] Preemption stop checkpoint written (exit 75). Requeuing SLURM job ${SLURM_JOB_ID:-none}."
  [[ -n "${SLURM_JOB_ID:-}" ]] && scontrol requeue "$SLURM_JOB_ID"
  exit 0
fi
if [[ "$RC" -ne 0 ]]; then
  echo "[naiss] Training failed with exit code $RC" >&2
  exit "$RC"
fi

# Post-run mandatory automated evaluation & M14 export reload verification (runs on GPU 0)
RUN_DIR=$("$PYTHON" -c "
import sys
from tcelm.config import load_config
overrides = [a for a in sys.argv[2:] if '=' in a]
cfg = load_config(sys.argv[1], overrides)
print(f'{cfg.run.out_dir}/{cfg.run.name}')
" "$CONFIG" "${EXTRA_ARGS[@]:-}")

EXPORT_DIR=$(ls -dt "${RUN_DIR}"/exports/final_* 2>/dev/null | head -n 1 || true)
CKPT_DIR=$(ls -dt "${RUN_DIR}"/checkpoints/step_* 2>/dev/null | head -n 1 || true)

if [[ -n "$EXPORT_DIR" ]]; then
  mkdir -p reports/naiss_phase1
  TAG=$(basename "$RUN_DIR")
  echo "[naiss] Running M14 reload check + docval + copy_lookup on $EXPORT_DIR"
  if [[ -n "$CKPT_DIR" ]]; then
    CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/phase1/verify_tier_a.py --mode reload \
      --ckpt "$CKPT_DIR" --export "$EXPORT_DIR" \
      --out "reports/naiss_phase1/reload_${TAG}.json"
  fi
  CUDA_VISIBLE_DEVICES=0 "$PYTHON" -m tcelm.eval.run docval --exact-bytes \
    --ckpt "$EXPORT_DIR" --sets val_fwe val_web_raw val_cosmo \
    --out "reports/naiss_phase1/docval_${TAG}.json"
  CUDA_VISIBLE_DEVICES=0 "$PYTHON" -m tcelm.eval.copy_lookup \
    --ckpt "$EXPORT_DIR" --sets val_fwe val_web_raw --kv-prompts 64 --bench-latency \
    --out "reports/naiss_phase1/copylookup_${TAG}.json"
  echo "[naiss] Completed all post-run evaluations for $TAG."
fi
