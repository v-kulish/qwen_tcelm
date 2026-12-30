#!/usr/bin/env bash
# Berzelius Hopper SLURM tokenization & tokenizer-training prep job for 110M x 32k SV+EN factorial.
# Trains v32k_b1mw_late & v32k_nl2b_u_v16k on 80 MB disjoint raw_over_4p4gb.jsonl.zst and stream-tokenizes
# 10.60 GB from raw_iso_22gb.jsonl.zst + locked val_sv/val_en onto /proj/sellma Lustre (~5-7 min, ~0.1 GPU-h).
#
#SBATCH --job-name=t3c-110m32k-prep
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
DATA_DST="${SELLMA_USER_DIR}/data/nltok_110m_32k"
PYTHON="${PYTHON:-$REPO/.venv/bin/python}"

cd "$REPO"
mkdir -p "$DATA_DST"
if [[ ! -e "${REPO}/data/nltok_110m_32k" ]]; then
  ln -s "$DATA_DST" "${REPO}/data/nltok_110m_32k"
fi

export PYTHONPATH=".:src"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_MODE=offline
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1

echo "[prep-110m-32k] host=$(hostname) job=${SLURM_JOB_ID:-local} git=$(git rev-parse --short HEAD) nproc=$(nproc)"
"$PYTHON" scripts/phase1/prep_nltok_110m_32k_hopper.py \
  --root data/nltok_110m_32k \
  --raw-280m-dir data/nltok_280m_128k \
  --raw-val-dir data/nltok_pilot_128k/raw_val \
  --tok-train-mb 80.0 \
  --iso-gb 10.0 \
  --total-gb 10.6 \
  --workers 12
echo "[prep-110m-32k] Done."
