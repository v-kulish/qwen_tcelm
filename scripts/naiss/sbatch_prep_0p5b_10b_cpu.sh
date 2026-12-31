#!/bin/bash
#SBATCH --account=berzelius-2026-377
#SBATCH --partition=berzelius-hopper-cpu
#SBATCH --job-name=p2-10b49k-prep
#SBATCH --cpus-per-task=64
#SBATCH --time=03:00:00
#SBATCH --output=/proj/sellma/users/x_vadku/logs/slurm_%j_%x.out
#SBATCH --error=/proj/sellma/users/x_vadku/logs/slurm_%j_%x.out

set -euo pipefail

REPO="/proj/sellma/users/x_vadku/pretrain1"
PYTHON="${REPO}/.venv/bin/python"
SPARK_BUNDLE="${REPO}/data/phase2_0p5b_10b_raw/spark_bundle"
RAW_OUT="${REPO}/data/phase2_0p5b_10b_raw"
TOK_OUT="${REPO}/data/phase2_0p5b_10b_49k"
WORKERS="${WORKERS:-48}"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_MODE=offline
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONPATH="${REPO}"

cd "$REPO"
echo "[p2-10b49k-prep] host=$(hostname) job=${SLURM_JOB_ID:-local} cpus=${SLURM_CPUS_PER_TASK:-$(nproc)} git=$(git rev-parse --short HEAD)"

# Step 1: Merge Spark SV+EN+Nordic+DE+FineMath bundle with Hopper local Code + Nemotron-Math-Textbooks
if [[ ! -f "${RAW_OUT}/raw_manifest.json" ]]; then
  RECOVER_FLAG=()
  if [[ ! -f "${SPARK_BUNDLE}/spark_over.jsonl.zst" || ! -f "${SPARK_BUNDLE}/spark_tok.jsonl.zst" ]]; then
    echo "[p2-10b49k-prep] Partial Spark bundle detected; enabling --recover-partial-spark (zero-upload Hopper top-up)"
    RECOVER_FLAG=(--recover-partial-spark)
  fi
  "$PYTHON" scripts/phase2/merge_0p5b_10b_hopper.py \
    --spark-bundle-dir "$SPARK_BUNDLE" \
    --locked-val-dir "${REPO}/data/nltok_pilot_128k/raw_val" \
    --out-dir "$RAW_OUT" \
    --code-iso-gb 3.20 \
    --nemotron-math-gb 0.96 \
    --over-frac 0.08 \
    --zstd-level 5 \
    "${RECOVER_FLAG[@]}"
else
  echo "[p2-10b49k-prep] Reusing existing ${RAW_OUT}/raw_manifest.json"
fi

# Step 2: Train V=49,152 clean NL2b-U tokenizer, pass all health gates, and stream-tokenize 10B + 4-domain val
"$PYTHON" scripts/phase2/prep_0p5b_10b_49k_hopper.py \
  --raw-dir "$RAW_OUT" \
  --out-root "$TOK_OUT" \
  --vocab-size 49152 \
  --dropout 0.05 \
  --workers "$WORKERS"

echo "[p2-10b49k-prep] COMPLETE!"
