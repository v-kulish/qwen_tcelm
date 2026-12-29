#!/usr/bin/env bash
# Berzelius Hopper SLURM job for Phase 1B Post-Training Latent Reasoning Eval (~0.3 GPU-h).
# Runs: (1) T_think in {1,2,4,6,8} recurrence scaling on TC-C1-Loop v2 vs v1,
#       (2) Latent World-Model + Heun ODE FM eval on TC-C1-FM v2 vs v1,
#       (3) Full manifold geometry (PR/d90/Ridge R^2) across all Phase 1B v2 vs v1 arms,
#       (4) Chunk Beam Search (B=1,2,4) across B1 + top v2 arms.
#
#SBATCH --job-name=p1b-latent-eval
#SBATCH --account=berzelius-2026-377
#SBATCH --gpus=1
#SBATCH --time=00:45:00
#SBATCH --output=/proj/sellma/users/x_vadku/logs/slurm_%j_%x.out
#SBATCH --error=/proj/sellma/users/x_vadku/logs/slurm_%j_%x.err

set -euo pipefail

SELLMA_USER_DIR="${SELLMA_USER_DIR:-/proj/sellma/users/x_vadku}"
if [[ -f "$SELLMA_USER_DIR/env.sh" ]]; then
  source "$SELLMA_USER_DIR/env.sh"
fi

REPO="${TCELM_REPO:-$SELLMA_USER_DIR/pretrain1}"
RUNS_DIR="${TCELM_RUNS_DIR:-$SELLMA_USER_DIR/runs}"
OUT_DIR="${RUNS_DIR}/reports_naiss_phase1b_110m"
PYTHON="${PYTHON:-$REPO/.venv/bin/python}"

cd "$REPO"
mkdir -p "$OUT_DIR"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_MODE=offline
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export TRITON_CACHE_DIR="/tmp/triton_cache_${USER}_${SLURM_JOB_ID:-local}"
export TORCHINDUCTOR_CACHE_DIR="/tmp/inductor_cache_${USER}_${SLURM_JOB_ID:-local}"
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"

echo "[p1b-eval] host=$(hostname) job=${SLURM_JOB_ID:-local} git=$(git rev-parse --short HEAD)"

CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/phase1/eval_phase1b_latent_reasoning.py \
  --runs-dir "$RUNS_DIR" \
  --val-dir data/val \
  --out "${OUT_DIR}/phase1b_latent_reasoning_eval_110m.json"
