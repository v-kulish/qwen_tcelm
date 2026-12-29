#!/usr/bin/env bash
# Parameterized Berzelius Hopper SLURM job for Track 3C Tier C-NL NL2b dropout sweep arms.
# Usage:
#   Single-run mode (e.g. cool0 Iso-FLOP or cool0 Iso-Data):
#     sbatch --job-name=NAME scripts/naiss/sbatch_nltok_nl2b_arm.sh <CFG> <RUN_NAME> <EVAL_JSON>
#   Dual-branch mode (Iso-FLOP 1242 + branched Iso-Data decay):
#     sbatch --job-name=NAME scripts/naiss/sbatch_nltok_nl2b_arm.sh <CFG> <RUN_NAME> <EVAL_JSON> <ISO_DECAY_START> <ISO_TOTAL_STEPS> <ISO_EVAL_JSON>
#
#SBATCH --job-name=t3c-nl2b-arm
#SBATCH --account=berzelius-2026-377
#SBATCH --gpus=1
#SBATCH --time=01:30:00
#SBATCH --output=/proj/sellma/users/x_vadku/logs/slurm_%j_%x.out
#SBATCH --error=/proj/sellma/users/x_vadku/logs/slurm_%j_%x.err

set -euo pipefail

if [[ $# -ne 3 && $# -ne 6 ]]; then
  echo "Usage: $0 <CFG> <RUN_NAME> <EVAL_JSON> [<ISO_DECAY_START> <ISO_TOTAL_STEPS> <ISO_EVAL_JSON>]" >&2
  exit 2
fi

CFG="$1"
RUN_NAME="$2"
EVAL_JSON="$3"
ISO_DECAY_START="${4:-}"
ISO_TOTAL_STEPS="${5:-}"
ISO_EVAL_JSON="${6:-}"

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

TOK_DIR="data/nltok_pilot_128k/tokenizers/nl2b"
REF_TOK="data/nltok_pilot_128k/tokenizers/nl1f"
RUN_DIR="${RUNS_DIR}/${RUN_NAME}"

find_final_export() {
  ls -1d "$1"/exports/final_* 2>/dev/null | sort | tail -n 1
}

echo "[${RUN_NAME}] host=$(hostname) job=${SLURM_JOB_ID:-local} git=$(git rev-parse --short HEAD) cfg=${CFG}"

if [[ ! -f "${RUN_DIR}/DONE" ]]; then
  echo "[${RUN_NAME}] Starting primary training..."
  CUDA_VISIBLE_DEVICES=0 "$PYTHON" -m tcelm.train.trainer \
    --config "$CFG" \
    "run.out_dir=${RUNS_DIR}" \
    "run.name=${RUN_NAME}" \
    "data.micro_batch_seqs=32" \
    "run.resume=auto"
else
  echo "[${RUN_NAME}] Primary run already DONE; skipping."
fi

EVAL_PATH="${OUT_DIR}/${EVAL_JSON}"
if [[ ! -f "$EVAL_PATH" ]]; then
  EXP_DIR="$(find_final_export "$RUN_DIR")"
  echo "[${RUN_NAME}] Evaluating export: ${EXP_DIR} -> ${EVAL_PATH}"
  CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/phase1/eval_nltok_pilot.py \
    --ckpt "$EXP_DIR" \
    --tokenizer "$TOK_DIR" \
    --ref-nl1f-tokenizer "$REF_TOK" \
    --out "$EVAL_PATH"
fi

if [[ -n "$ISO_DECAY_START" ]]; then
  ISO_NAME="${RUN_NAME}_isodata"
  ISO_DIR="${RUNS_DIR}/${ISO_NAME}"
  MILESTONE_TAG="$(printf 'step_%06d' "$ISO_DECAY_START")"

  if [[ ! -f "${ISO_DIR}/DONE" ]]; then
    if [[ -d "${ISO_DIR}/checkpoints" ]] && ls -1d "${ISO_DIR}"/checkpoints/step_* >/dev/null 2>&1; then
      RESUME_ARG="run.resume=auto"
    else
      RESUME_ARG="run.resume=${RUN_DIR}/checkpoints/${MILESTONE_TAG}"
    fi
    echo "[${RUN_NAME}] Starting Iso-Data branch (${ISO_DECAY_START} -> ${ISO_TOTAL_STEPS})"
    CUDA_VISIBLE_DEVICES=0 "$PYTHON" -m tcelm.train.trainer \
      --config "$CFG" \
      "run.out_dir=${RUNS_DIR}" \
      "run.name=${ISO_NAME}" \
      "run.branch_of=${RUN_NAME}@${ISO_DECAY_START}" \
      "data.micro_batch_seqs=32" \
      "$RESUME_ARG" \
      "train.total_steps=${ISO_TOTAL_STEPS}" \
      "train.decay_start=${ISO_DECAY_START}" \
      "train.ckpt_milestones=[]"
  else
    echo "[${RUN_NAME}] Iso-Data branch already DONE; skipping."
  fi

  ISO_EVAL_PATH="${OUT_DIR}/${ISO_EVAL_JSON}"
  if [[ ! -f "$ISO_EVAL_PATH" ]]; then
    EXP_DIR="$(find_final_export "$ISO_DIR")"
    echo "[${RUN_NAME}] Evaluating Iso-Data export: ${EXP_DIR} -> ${ISO_EVAL_PATH}"
    CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/phase1/eval_nltok_pilot.py \
      --ckpt "$EXP_DIR" \
      --tokenizer "$TOK_DIR" \
      --ref-nl1f-tokenizer "$REF_TOK" \
      --out "$ISO_EVAL_PATH"
  fi
  rm -rf "${ISO_DIR}/checkpoints"
fi

rm -rf "${RUN_DIR}/checkpoints"
echo "[${RUN_NAME}] All requested training & evals complete; pruned optimizer checkpoints."
