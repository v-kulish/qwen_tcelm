#!/usr/bin/env bash
# Berzelius Hopper SLURM tokenization job for Track 3C 280M SV+EN scale-up (26.40 GB x 3 arms).
# Uses 1 GPU slot (= 14 CPU cores, 256 GB RAM on Berzelius) to tokenize B0, B1-MW, NL2b(p=0.15)
# directly onto /proj/sellma Lustre (~15-22 min = ~0.3 GPU-h).
#
#SBATCH --job-name=t3c-280m-prep
#SBATCH --account=berzelius-2026-377
#SBATCH --gpus=1
#SBATCH --time=01:30:00
#SBATCH --output=/proj/sellma/users/x_vadku/logs/slurm_%j_%x.out
#SBATCH --error=/proj/sellma/users/x_vadku/logs/slurm_%j_%x.err

set -euo pipefail

SELLMA_USER_DIR="${SELLMA_USER_DIR:-/proj/sellma/users/x_vadku}"
if [[ -f "$SELLMA_USER_DIR/env.sh" ]]; then
  source "$SELLMA_USER_DIR/env.sh"
fi

REPO="${TCELM_REPO:-$SELLMA_USER_DIR/pretrain1}"
PYTHON="${PYTHON:-$REPO/.venv/bin/python}"

cd "$REPO"
export PYTHONPATH=".:src"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_MODE=offline
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1

echo "[t3c-280m-prep] host=$(hostname) job=${SLURM_JOB_ID:-local} git=$(git rev-parse --short HEAD) nproc=$(nproc)"
"$PYTHON" scripts/phase1/tokenize_nltok_280m_hopper.py \
  --root data/nltok_280m_128k \
  --pilot-dir data/nltok_pilot_128k \
  --workers 12
echo "[t3c-280m-prep] Done."
