#!/usr/bin/env bash
# Berzelius Hopper SLURM tokenizer training, full diagnostic verification, and 10.60 GB stream tokenization
# for clean NL2b-U (`nl2b_u_v20k_s50`, Fix N1: V_init=60%, min_pmi=2.5, min_split_frac=0.50, allow_d0=True).
#
#SBATCH --job-name=t3c-110m32k-v2prep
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
DATA_DST="${SELLMA_USER_DIR}/data/nltok_110m_32k_v2"
PYTHON="${PYTHON:-$REPO/.venv/bin/python}"

cd "$REPO"
mkdir -p "$DATA_DST"
if [[ ! -e "${REPO}/data/nltok_110m_32k_v2" ]]; then
  ln -s "$DATA_DST" "${REPO}/data/nltok_110m_32k_v2"
fi

export PYTHONPATH=".:src"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_MODE=offline
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1

echo "[prep-110m-32k-v2] host=$(hostname) job=${SLURM_JOB_ID:-local} git=$(git rev-parse --short HEAD) nproc=$(nproc)"
"$PYTHON" scripts/phase1/prep_nltok_110m_32k_v2_hopper.py \
  --root data/nltok_110m_32k_v2 \
  --ref-v1-summary data/nltok_110m_32k/summary.json \
  --raw-280m-dir data/nltok_280m_128k \
  --raw-val-dir data/nltok_pilot_128k/raw_val \
  --tok-train-mb 80.0 \
  --iso-gb 10.0 \
  --total-gb 10.6 \
  --dropout 0.05 \
  --workers 12
echo "[prep-110m-32k-v2] Done."
