#!/usr/bin/env bash
# Berzelius Hopper SLURM job for Track 3C Tier C-NL Arm 5/5 (NL2b: Iso-FLOP 1242 steps + Iso-Data 866->1082).
# Runs on 1x H200 (~0.4 GPU-h total) with exact same global batch (128 seqs x 2048 = 262,144 tok) as Spark pilot.
#
#SBATCH --job-name=t3c-nl2b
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
RUNS_DIR="${TCELM_RUNS_DIR:-$SELLMA_USER_DIR/runs}"
OUT_DIR="${RUNS_DIR}/reports_nltok_pilot"
PYTHON="${PYTHON:-$REPO/.venv/bin/python}"

cd "$REPO"
mkdir -p "$OUT_DIR"

export PYTHONPATH=src
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_MODE=offline
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export TRITON_CACHE_DIR="/tmp/triton_cache_${USER}_${SLURM_JOB_ID:-local}"
export TORCHINDUCTOR_CACHE_DIR="/tmp/inductor_cache_${USER}_${SLURM_JOB_ID:-local}"
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"

CFG="configs/train/phase1/nltok_110m_nl2b.yaml"
TOK_DIR="data/nltok_pilot_128k/tokenizers/nl2b"
REF_TOK="data/nltok_pilot_128k/tokenizers/nl1f"
RUN_NAME="nltok_110m_nl2b"
RUN_DIR="${RUNS_DIR}/${RUN_NAME}"
ISO_NAME="${RUN_NAME}_isodata"
ISO_DIR="${RUNS_DIR}/${ISO_NAME}"

find_final_export() {
  ls -1d "$1"/exports/final_* 2>/dev/null | sort | tail -n 1
}

echo "[t3c-nl2b] host=$(hostname) job=${SLURM_JOB_ID:-local} git=$(git rev-parse --short HEAD)"

if [[ ! -f "${RUN_DIR}/DONE" ]]; then
  echo "[t3c-nl2b] Starting Iso-FLOP training (1242 steps, milestone=866)"
  CUDA_VISIBLE_DEVICES=0 "$PYTHON" -m tcelm.train.trainer \
    --config "$CFG" \
    "run.out_dir=${RUNS_DIR}" \
    "data.micro_batch_seqs=32" \
    "run.resume=auto"
else
  echo "[t3c-nl2b] Iso-FLOP already DONE; skipping."
fi

EVAL_ISOFLOP="${OUT_DIR}/${RUN_NAME}_isoflop.json"
if [[ ! -f "$EVAL_ISOFLOP" ]]; then
  EXP_DIR="$(find_final_export "$RUN_DIR")"
  echo "[t3c-nl2b] Evaluating Iso-FLOP export: ${EXP_DIR}"
  CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/phase1/eval_nltok_pilot.py \
    --ckpt "$EXP_DIR" \
    --tokenizer "$TOK_DIR" \
    --ref-nl1f-tokenizer "$REF_TOK" \
    --out "$EVAL_ISOFLOP"
fi

if [[ ! -f "${ISO_DIR}/DONE" ]]; then
  if [[ -d "${ISO_DIR}/checkpoints" ]] && ls -1d "${ISO_DIR}"/checkpoints/step_* >/dev/null 2>&1; then
    RESUME_ARG="run.resume=auto"
  else
    RESUME_ARG="run.resume=${RUN_DIR}/checkpoints/step_000866"
  fi
  echo "[t3c-nl2b] Starting Iso-Data branch (866 -> 1082)"
  CUDA_VISIBLE_DEVICES=0 "$PYTHON" -m tcelm.train.trainer \
    --config "$CFG" \
    "run.out_dir=${RUNS_DIR}" \
    "run.name=${ISO_NAME}" \
    "run.branch_of=${RUN_NAME}@866" \
    "data.micro_batch_seqs=32" \
    "$RESUME_ARG" \
    "train.total_steps=1082" \
    "train.decay_start=866" \
    "train.ckpt_milestones=[]"
else
  echo "[t3c-nl2b] Iso-Data already DONE; skipping."
fi

EVAL_ISODATA="${OUT_DIR}/${RUN_NAME}_isodata.json"
if [[ ! -f "$EVAL_ISODATA" ]]; then
  EXP_DIR="$(find_final_export "$ISO_DIR")"
  echo "[t3c-nl2b] Evaluating Iso-Data export: ${EXP_DIR}"
  CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/phase1/eval_nltok_pilot.py \
    --ckpt "$EXP_DIR" \
    --tokenizer "$TOK_DIR" \
    --ref-nl1f-tokenizer "$REF_TOK" \
    --out "$EVAL_ISODATA"
fi

rm -rf "${ISO_DIR}/checkpoints" "${RUN_DIR}/checkpoints"
echo "[t3c-nl2b] Completed Iso-FLOP & Iso-Data training + evals and pruned optimizer checkpoints."
