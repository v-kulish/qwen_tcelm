#!/usr/bin/env bash
# Berzelius Hopper 1x H200 SLURM job for the 6-arm fixed 110M x 32k v2 clean NL2b-U wave:
#   {B1, Dyn v4, Loop v4 K=4, Loop v4 K=8, LoopDyn D1, LoopFM K=8 A2} x clean NL2b-U (v20k_pmi2p5_s50, p=0.05)
#
# Saves full resumable checkpoints every 400 steps (ckpt_keep=4) + graceful SIGTERM checkpointing so
# runs resume cleanly if the shared monthly project allocation hits its limit before completion.
#
# Usage:
#   sbatch --job-name=<jname> scripts/naiss/sbatch_nltok_110m_32k_v2_arm.sh <RUN_NAME> <CFG>
#
#SBATCH --job-name=t3c-110m32k-v2
#SBATCH --account=berzelius-2026-377
#SBATCH --gpus=1
#SBATCH --time=04:00:00
#SBATCH --signal=B:TERM@180
#SBATCH --requeue
#SBATCH --output=/proj/sellma/users/x_vadku/logs/slurm_%j_%x.out
#SBATCH --error=/proj/sellma/users/x_vadku/logs/slurm_%j_%x.err

set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "Usage: $0 <RUN_NAME> <CFG>" >&2
  exit 2
fi

RUN_NAME="$1"
CFG="$2"
ARM="nl2b_u_v20k_s50_p05"
TOK_DIR="data/nltok_110m_32k_v2/tokenizers/nl2b_u_v20k_s50"

SELLMA_USER_DIR="${SELLMA_USER_DIR:-/proj/sellma/users/x_vadku}"
if [[ -f "$SELLMA_USER_DIR/env.sh" ]]; then
  source "$SELLMA_USER_DIR/env.sh"
fi

REPO="${TCELM_REPO:-$SELLMA_USER_DIR/pretrain1}"
RUNS_DIR="${TCELM_RUNS_DIR:-$SELLMA_USER_DIR/runs}"
OUT_DIR="${RUNS_DIR}/reports_nltok_110m_32k_v2"
PYTHON="${PYTHON:-$REPO/.venv/bin/python}"
SUMMARY_JSON="${REPO}/data/nltok_110m_32k_v2/summary.json"

cd "$REPO"
mkdir -p "$OUT_DIR"

export PYTHONPATH=".:src"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_MODE=offline
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export TRITON_CACHE_DIR="/tmp/triton_cache_${USER}_${SLURM_JOB_ID:-local}"
export TORCHINDUCTOR_CACHE_DIR="/tmp/inductor_cache_${USER}_${SLURM_JOB_ID:-local}"
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"

if [[ ! -f "$SUMMARY_JSON" ]]; then
  echo "[${RUN_NAME}] ERROR: missing ${SUMMARY_JSON}" >&2
  exit 3
fi

read -r ISO_FLOP_STEPS ISO_FLOP_DECAY ISO_DATA_STEPS ISO_DATA_DECAY EOS_ID < <("$PYTHON" -c "
import json, sys
s = json.load(open(sys.argv[1]))
sc = s['schedules'][sys.argv[2]]
print(sc['iso_flop_steps'], sc['iso_flop_decay_start'], sc['iso_data_steps'], sc['iso_data_decay_start'], s['eos_id'])
" "$SUMMARY_JSON" "$ARM")

RUN_DIR="${RUNS_DIR}/${RUN_NAME}"
NEED_ISODATA_BRANCH=0
if [[ "$ISO_DATA_STEPS" -lt "$ISO_FLOP_STEPS" ]]; then
  NEED_ISODATA_BRANCH=1
fi

find_final_export() {
  ls -1d "$1"/exports/final_* 2>/dev/null | sort | tail -n 1
}

preserve_final_extra() {
  local rdir="$1"
  local fstep="$2"
  local src="${rdir}/checkpoints/$(printf 'step_%06d' "$fstep")/extra.pt"
  if [[ -f "$src" && ! -f "${rdir}/final_extra.pt" ]]; then
    cp -f "$src" "${rdir}/final_extra.pt"
    echo "[${RUN_NAME}] Preserved ${rdir}/final_extra.pt"
  fi
}

run_train() {
  set +e
  "$PYTHON" -m tcelm.train.trainer "$@"
  RC=$?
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

echo "[${RUN_NAME}] host=$(hostname) job=${SLURM_JOB_ID:-local} git=$(git rev-parse --short HEAD) eos=${EOS_ID}"
echo "[${RUN_NAME}] schedules: iso_flop=${ISO_FLOP_STEPS} (decay=${ISO_FLOP_DECAY}), iso_data=${ISO_DATA_STEPS} (decay=${ISO_DATA_DECAY}), branch=${NEED_ISODATA_BRANCH}"

MILESTONES="[]"
if [[ "$NEED_ISODATA_BRANCH" -eq 1 ]]; then
  MILESTONES="[${ISO_DATA_DECAY}]"
fi

# 1. Primary Iso-FLOP training (ckpt_every=400, ckpt_keep=4 from YAML)
if [[ ! -f "${RUN_DIR}/DONE" ]]; then
  echo "[${RUN_NAME}] Starting Iso-FLOP training (${ISO_FLOP_STEPS} steps, decay=${ISO_FLOP_DECAY})..."
  run_train \
    --config "$CFG" \
    "run.out_dir=${RUNS_DIR}" \
    "run.name=${RUN_NAME}" \
    "data.micro_batch_seqs=16" \
    "train.total_steps=${ISO_FLOP_STEPS}" \
    "train.decay_start=${ISO_FLOP_DECAY}" \
    "train.ckpt_milestones=${MILESTONES}" \
    "run.resume=auto"
else
  echo "[${RUN_NAME}] Iso-FLOP already DONE; skipping."
fi

preserve_final_extra "$RUN_DIR" "$ISO_FLOP_STEPS"

# 2. Iso-FLOP Stage 2/3 eval + TC manifold / Loop / Dyn / FM audit
EVAL_ISOFLOP="${OUT_DIR}/${RUN_NAME}_isoflop.json"
if [[ ! -f "$EVAL_ISOFLOP" ]]; then
  EXP_DIR="$(find_final_export "$RUN_DIR")"
  FM_ARGS=()
  [[ -f "${RUN_DIR}/final_extra.pt" ]] && FM_ARGS=(--fm-extra "${RUN_DIR}/final_extra.pt")
  echo "[${RUN_NAME}] Evaluating Iso-FLOP export: ${EXP_DIR} -> ${EVAL_ISOFLOP}"
  "$PYTHON" scripts/phase1/eval_nltok_pilot.py \
    --ckpt "$EXP_DIR" \
    --tokenizer "$TOK_DIR" \
    --ref-nl1f-tokenizer "$TOK_DIR" \
    --raw-val-dir data/nltok_pilot_128k/raw_val \
    --eos-id "$EOS_ID" \
    --tc-loop-audit \
    "${FM_ARGS[@]}" \
    --out "$EVAL_ISOFLOP"
fi

# 3. Matched 20% Iso-Data decay branch (only when iso_data_steps < iso_flop_steps)
if [[ "$NEED_ISODATA_BRANCH" -eq 1 ]]; then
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
    run_train \
      --config "$CFG" \
      "run.out_dir=${RUNS_DIR}" \
      "run.name=${ISO_NAME}" \
      "run.branch_of=${RUN_NAME}@${ISO_DATA_DECAY}" \
      "data.micro_batch_seqs=16" \
      "$RESUME_ARG" \
      "train.total_steps=${ISO_DATA_STEPS}" \
      "train.decay_start=${ISO_DATA_DECAY}" \
      "train.ckpt_milestones=[]"
  else
    echo "[${RUN_NAME}] Iso-Data already DONE; skipping."
  fi

  preserve_final_extra "$ISO_DIR" "$ISO_DATA_STEPS"

  EVAL_ISODATA="${OUT_DIR}/${RUN_NAME}_isodata.json"
  if [[ ! -f "$EVAL_ISODATA" ]]; then
    EXP_DIR="$(find_final_export "$ISO_DIR")"
    FM_ARGS=()
    [[ -f "${ISO_DIR}/final_extra.pt" ]] && FM_ARGS=(--fm-extra "${ISO_DIR}/final_extra.pt")
    echo "[${RUN_NAME}] Evaluating Iso-Data export: ${EXP_DIR} -> ${EVAL_ISODATA}"
    "$PYTHON" scripts/phase1/eval_nltok_pilot.py \
      --ckpt "$EXP_DIR" \
      --tokenizer "$TOK_DIR" \
      --ref-nl1f-tokenizer "$TOK_DIR" \
      --raw-val-dir data/nltok_pilot_128k/raw_val \
      --eos-id "$EOS_ID" \
      --tc-loop-audit \
      "${FM_ARGS[@]}" \
      --out "$EVAL_ISODATA"
  fi
  rm -rf "${ISO_DIR}/checkpoints"
fi

rm -rf "${RUN_DIR}/checkpoints"
echo "[${RUN_NAME}] Completed 110M x 32k v2 training & evaluations; pruned optimizer checkpoints."
