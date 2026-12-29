#!/usr/bin/env bash
# Fast (~2 min, ~0.03 GPU-h) mechanistic diagnostic on trained Phase 1 280M LZ-Pre checkpoint.
#
#SBATCH --job-name=diag-lzpre
#SBATCH --account=berzelius-2026-377
#SBATCH --gpus=1
#SBATCH --time=00:15:00
#SBATCH --output=/proj/sellma/users/x_vadku/logs/slurm_%j_%x.out
#SBATCH --error=/proj/sellma/users/x_vadku/logs/slurm_%j_%x.err

set -euo pipefail

SELLMA_USER_DIR="${SELLMA_USER_DIR:-/proj/sellma/users/x_vadku}"
if [[ -f "$SELLMA_USER_DIR/env.sh" ]]; then
  source "$SELLMA_USER_DIR/env.sh"
fi

REPO="${TCELM_REPO:-$SELLMA_USER_DIR/pretrain1}"
RUNS_DIR="${TCELM_RUNS_DIR:-$SELLMA_USER_DIR/runs}"
OUT_DIR="${RUNS_DIR}/reports_naiss_phase1"
PYTHON="${PYTHON:-$REPO/.venv/bin/python}"

cd "$REPO"
mkdir -p "$OUT_DIR"

export PYTHONPATH=src
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_MODE=offline
export TRITON_CACHE_DIR="/tmp/triton_cache_${USER}_${SLURM_JOB_ID:-local}"
export TORCHINDUCTOR_CACHE_DIR="/tmp/inductor_cache_${USER}_${SLURM_JOB_ID:-local}"
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"

CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/phase1/diag_lz_pre.py \
  --ckpt "${RUNS_DIR}/naiss_280m_6b_lz_pre_s0/exports/final_5.99995B_decayed_step005722" \
  --val-dir data/val \
  --out "${OUT_DIR}/diag_lz_pre_280m.json"
