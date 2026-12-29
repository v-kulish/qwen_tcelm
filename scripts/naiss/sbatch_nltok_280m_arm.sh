#!/usr/bin/env bash
# Berzelius Hopper 4x H200 SLURM job for Track 3C 280M SV+EN Scale-Up (B0, B1-MW, NL2b p=0.15).
# Reads exact Iso-FLOP (~4.475B tok) and Iso-Data (22.00 GB UTF-8) step budgets from
# data/nltok_280m_128k/summary.json, trains on 4x H200 DDP (~2.0-2.5h wall-clock), runs full
# Stage 2/3 evaluation on GPU 0, and prunes optimizer checkpoints.
#
# Usage:
#   sbatch --job-name=t3c-280m-b0   scripts/naiss/sbatch_nltok_280m_arm.sh b0          configs/train/phase1/nltok_280m_b0.yaml          data/nltok_pilot_128k/tokenizers/b0
#   sbatch --job-name=t3c-280m-b1mw scripts/naiss/sbatch_nltok_280m_arm.sh b1mw        configs/train/phase1/nltok_280m_b1mw.yaml        data/nltok_pilot_128k/tokenizers/b1mw
#   sbatch --job-name=t3c-280m-nl2b scripts/naiss/sbatch_nltok_280m_arm.sh nl2b_drop15 configs/train/phase1/nltok_280m_nl2b_drop15.yaml data/nltok_pilot_128k/tokenizers/nl2b
#
#SBATCH --job-name=t3c-280m-arm
#SBATCH --account=berzelius-2026-377
#SBATCH --gpus=4
#SBATCH --time=04:30:00
#SBATCH --signal=B:TERM@180
#SBATCH --requeue
#SBATCH --output=/proj/sellma/users/x_vadku/logs/slurm_%j_%x.out
#SBATCH --error=/proj/sellma/users/x_vadku/logs/slurm_%j_%x.err

set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "Usage: $0 <ARM: b0|b1mw|nl2b_drop15> <CFG> <TOK_DIR>" >&2
  exit 2
fi

ARM="$1"
CFG="$2"
TOK_DIR="$3"

SELLMA_USER_DIR="${SELLMA_USER_DIR:-/proj/sellma/users/x_vadku}"
if [[ -f "$SELLMA_USER_DIR/env.sh" ]]; then
  source "$SELLMA_USER_DIR/env.sh"
fi

REPO="${TCELM_REPO:-$SELLMA_USER_DIR/pretrain1}"
RUNS_DIR="${TCELM_RUNS_DIR:-$SELLMA_USER_DIR/runs}"
OUT_DIR="${RUNS_DIR}/reports_nltok_280m"
PYTHON="${PYTHON:-$REPO/.venv/bin/python}"
SUMMARY_JSON="${REPO}/data/nltok_280m_128k/summary.json"

cd "$REPO"
mkdir -p "$OUT_DIR"

export PYTHONPATH=src
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_MODE=offline
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export NCCL_ASYNC_ERROR_HANDLING=1
export TRITON_CACHE_DIR="/tmp/triton_cache_${USER}_${SLURM_JOB_ID:-local}"
export TORCHINDUCTOR_CACHE_DIR="/tmp/inductor_cache_${USER}_${SLURM_JOB_ID:-local}"
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"

if [[ ! -f "$SUMMARY_JSON" ]]; then
  echo "[t3c-280m-${ARM}] ERROR: missing ${SUMMARY_JSON}" >&2
  exit 3
fi

read -r ISO_FLOP_STEPS ISO_FLOP_DECAY ISO_DATA_STEPS ISO_DATA_DECAY < <("$PYTHON" -c "
import json, sys
s = json.load(open(sys.argv[1]))
sc = s['schedules'][sys.argv[2]]
print(sc['iso_flop_steps'], sc['iso_flop_decay_start'], sc['iso_data_steps'], sc['iso_data_decay_start'])
" "$SUMMARY_JSON" "$ARM")

NGPU="${NGPU:-$(nvidia-smi -L | wc -l)}"
REF_TOK="data/nltok_pilot_128k/tokenizers/nl1f"
RUN_NAME="nltok_280m_${ARM}"
RUN_DIR="${RUNS_DIR}/${RUN_NAME}"

find_final_export() {
  ls -1d "$1"/exports/final_* 2>/dev/null | sort | tail -n 1
}

run_ddp_train() {
  set +e
  if [[ "$NGPU" -gt 1 ]]; then
    "$PYTHON" -m torch.distributed.run --standalone --nproc_per_node="$NGPU" \
      -m tcelm.train.trainer "$@"
    RC=$?
  else
    "$PYTHON" -m tcelm.train.trainer "$@"
    RC=$?
  fi
  set -e
  if [[ "$RC" -eq 75 ]]; then
    echo "[${RUN_NAME}] Preemption stop checkpoint written (exit 75). Requeuing job ${SLURM_JOB_ID:-none}."
    [[ -n "${SLURM_JOB_ID:-}" ]] && scontrol requeue "$SLURM_JOB_ID"
    exit 0
  fi
  if [[ "$RC" -ne 0 ]]; then
    echo "[${RUN_NAME}] Training failed with exit code $RC" >&2
    exit "$RC"
  fi
}

echo "[${RUN_NAME}] host=$(hostname) job=${SLURM_JOB_ID:-local} NGPU=${NGPU} git=$(git rev-parse --short HEAD)"
echo "[${RUN_NAME}] schedules: iso_flop=${ISO_FLOP_STEPS} (decay=${ISO_FLOP_DECAY}), iso_data=${ISO_DATA_STEPS} (decay=${ISO_DATA_DECAY})"

if [[ "$ARM" == "b0" ]]; then
  MS_OVERRIDE="train.ckpt_milestones=[]"
else
  MS_OVERRIDE="train.ckpt_milestones=[${ISO_DATA_DECAY}]"
fi

# 1. Primary Iso-FLOP training
if [[ ! -f "${RUN_DIR}/DONE" ]]; then
  echo "[${RUN_NAME}] Starting Iso-FLOP training (${ISO_FLOP_STEPS} steps, decay=${ISO_FLOP_DECAY})..."
  run_ddp_train \
    --config "$CFG" \
    "run.out_dir=${RUNS_DIR}" \
    "run.name=${RUN_NAME}" \
    "data.micro_batch_seqs=8" \
    "train.total_steps=${ISO_FLOP_STEPS}" \
    "train.decay_start=${ISO_FLOP_DECAY}" \
    "$MS_OVERRIDE" \
    "run.resume=auto"
else
  echo "[${RUN_NAME}] Iso-FLOP already DONE; skipping."
fi

# 2. Iso-FLOP evaluation on GPU 0
EVAL_ISOFLOP="${OUT_DIR}/${RUN_NAME}_isoflop.json"
if [[ ! -f "$EVAL_ISOFLOP" ]]; then
  EXP_DIR="$(find_final_export "$RUN_DIR")"
  echo "[${RUN_NAME}] Evaluating Iso-FLOP export: ${EXP_DIR} -> ${EVAL_ISOFLOP}"
  CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/phase1/eval_nltok_pilot.py \
    --ckpt "$EXP_DIR" \
    --tokenizer "$TOK_DIR" \
    --ref-nl1f-tokenizer "$REF_TOK" \
    --raw-val-dir data/nltok_pilot_128k/raw_val \
    --out "$EVAL_ISOFLOP"
fi

# 3. Matched 20% Iso-Data decay branch for compressed arms (B1-MW, NL2b)
if [[ "$ARM" != "b0" ]]; then
  ISO_NAME="${RUN_NAME}_isodata"
  ISO_DIR="${RUNS_DIR}/${ISO_NAME}"
  MILESTONE_TAG="$(printf 'step_%06d' "$ISO_DATA_DECAY")"

  if [[ ! -f "${ISO_DIR}/DONE" ]]; then
    if [[ -d "${ISO_DIR}/checkpoints" ]] && ls -1d "${ISO_DIR}"/checkpoints/step_* >/dev/null 2>&1; then
      RESUME_ARG="run.resume=auto"
    else
      RESUME_ARG="run.resume=${RUN_DIR}/checkpoints/${MILESTONE_TAG}"
    fi
    echo "[${RUN_NAME}] Starting Iso-Data branch (${ISO_DATA_DECAY} -> ${ISO_DATA_STEPS})..."
    run_ddp_train \
      --config "$CFG" \
      "run.out_dir=${RUNS_DIR}" \
      "run.name=${ISO_NAME}" \
      "run.branch_of=${RUN_NAME}@${ISO_DATA_DECAY}" \
      "data.micro_batch_seqs=8" \
      "$RESUME_ARG" \
      "train.total_steps=${ISO_DATA_STEPS}" \
      "train.decay_start=${ISO_DATA_DECAY}" \
      "train.ckpt_milestones=[]"
  else
    echo "[${RUN_NAME}] Iso-Data already DONE; skipping."
  fi

  EVAL_ISODATA="${OUT_DIR}/${RUN_NAME}_isodata.json"
  if [[ ! -f "$EVAL_ISODATA" ]]; then
    EXP_DIR="$(find_final_export "$ISO_DIR")"
    echo "[${RUN_NAME}] Evaluating Iso-Data export: ${EXP_DIR} -> ${EVAL_ISODATA}"
    CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/phase1/eval_nltok_pilot.py \
      --ckpt "$EXP_DIR" \
      --tokenizer "$TOK_DIR" \
      --ref-nl1f-tokenizer "$REF_TOK" \
      --raw-val-dir data/nltok_pilot_128k/raw_val \
      --out "$EVAL_ISODATA"
  fi
  rm -rf "${ISO_DIR}/checkpoints"
fi

rm -rf "${RUN_DIR}/checkpoints"
echo "[${RUN_NAME}] Completed all 280M training & evaluations; pruned optimizer checkpoints."
