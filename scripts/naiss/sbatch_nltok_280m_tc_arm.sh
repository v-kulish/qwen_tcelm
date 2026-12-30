#!/usr/bin/env bash
# Berzelius Hopper 4x H200 SLURM job for Track 3C + Track 2 Composition (Wave 3, D-062 cooldown-coupled):
# 280M SV+EN (V=128k) Two-Clock variants (TC-C1-FM v2 K=4, TC-Dyn v2, etc.) x NL2b (p=0.15).
# Reads exact Iso-FLOP (4,255 steps) & Iso-Data (22.00 GB UTF-8, 3,702 steps) schedules from
# data/nltok_280m_128k/summary.json, trains on 4x H200 DDP (~2.5-3.2h wall-clock),
# preserves compact final_extra.pt (~22 MB for FM rollout audit), runs full Stage 2/3 NL-Tok eval
# + --tc-loop-audit (PR/d99 + Dyn/FM/Loop diagnostics) on GPU 0, and prunes optimizer checkpoints.
#
# Usage:
#   sbatch --job-name=t3c-280m-fmnl2b  scripts/naiss/sbatch_nltok_280m_tc_arm.sh nltok_280m_tc_fm_v2_nl2b_drop15  nl2b_drop15 configs/train/phase1/nltok_280m_tc_fm_v2_nl2b_drop15.yaml  data/nltok_pilot_128k/tokenizers/nl2b
#   sbatch --job-name=t3c-280m-dynnl2b scripts/naiss/sbatch_nltok_280m_tc_arm.sh nltok_280m_tc_dyn_v2_nl2b_drop15 nl2b_drop15 configs/train/phase1/nltok_280m_tc_dyn_v2_nl2b_drop15.yaml data/nltok_pilot_128k/tokenizers/nl2b
#
#SBATCH --job-name=t3c-280m-tc
#SBATCH --account=berzelius-2026-377
#SBATCH --gpus=4
#SBATCH --time=05:00:00
#SBATCH --signal=B:TERM@180
#SBATCH --requeue
#SBATCH --output=/proj/sellma/users/x_vadku/logs/slurm_%j_%x.out
#SBATCH --error=/proj/sellma/users/x_vadku/logs/slurm_%j_%x.err

set -euo pipefail

if [[ $# -ne 4 ]]; then
  echo "Usage: $0 <RUN_NAME> <ARM: b1mw|nl2b_drop15> <CFG> <TOK_DIR>" >&2
  exit 2
fi

RUN_NAME="$1"
ARM="$2"
CFG="$3"
TOK_DIR="$4"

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
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export TRITON_CACHE_DIR="/tmp/triton_cache_${USER}_${SLURM_JOB_ID:-local}"
export TORCHINDUCTOR_CACHE_DIR="/tmp/inductor_cache_${USER}_${SLURM_JOB_ID:-local}"
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"

if [[ ! -f "$SUMMARY_JSON" ]]; then
  echo "[${RUN_NAME}] ERROR: missing ${SUMMARY_JSON}" >&2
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
RUN_DIR="${RUNS_DIR}/${RUN_NAME}"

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

# 1. Primary Iso-FLOP training (saves milestone at ISO_DATA_DECAY for matched 20% Iso-Data branch)
if [[ ! -f "${RUN_DIR}/DONE" ]]; then
  echo "[${RUN_NAME}] Starting Iso-FLOP training (${ISO_FLOP_STEPS} steps, decay=${ISO_FLOP_DECAY})..."
  run_ddp_train \
    --config "$CFG" \
    "run.out_dir=${RUNS_DIR}" \
    "run.name=${RUN_NAME}" \
    "data.micro_batch_seqs=8" \
    "train.total_steps=${ISO_FLOP_STEPS}" \
    "train.decay_start=${ISO_FLOP_DECAY}" \
    "train.ckpt_milestones=[${ISO_DATA_DECAY}]" \
    "run.resume=auto"
else
  echo "[${RUN_NAME}] Iso-FLOP already DONE; skipping."
fi

preserve_final_extra "$RUN_DIR" "$ISO_FLOP_STEPS"

# 2. Iso-FLOP evaluation + TC manifold / Dyn / FM audit on GPU 0
EVAL_ISOFLOP="${OUT_DIR}/${RUN_NAME}_isoflop.json"
if [[ ! -f "$EVAL_ISOFLOP" ]]; then
  EXP_DIR="$(find_final_export "$RUN_DIR")"
  FM_ARGS=()
  [[ -f "${RUN_DIR}/final_extra.pt" ]] && FM_ARGS=(--fm-extra "${RUN_DIR}/final_extra.pt")
  echo "[${RUN_NAME}] Evaluating Iso-FLOP export: ${EXP_DIR} -> ${EVAL_ISOFLOP}"
  CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/phase1/eval_nltok_pilot.py \
    --ckpt "$EXP_DIR" \
    --tokenizer "$TOK_DIR" \
    --ref-nl1f-tokenizer "$REF_TOK" \
    --raw-val-dir data/nltok_pilot_128k/raw_val \
    --tc-loop-audit \
    "${FM_ARGS[@]}" \
    --out "$EVAL_ISOFLOP"
fi

# 3. Matched 20% Iso-Data decay branch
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

preserve_final_extra "$ISO_DIR" "$ISO_DATA_STEPS"

# 4. Iso-Data evaluation + TC manifold / Dyn / FM audit on GPU 0
EVAL_ISODATA="${OUT_DIR}/${RUN_NAME}_isodata.json"
if [[ ! -f "$EVAL_ISODATA" ]]; then
  EXP_DIR="$(find_final_export "$ISO_DIR")"
  FM_ARGS=()
  [[ -f "${ISO_DIR}/final_extra.pt" ]] && FM_ARGS=(--fm-extra "${ISO_DIR}/final_extra.pt")
  echo "[${RUN_NAME}] Evaluating Iso-Data export: ${EXP_DIR} -> ${EVAL_ISODATA}"
  CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/phase1/eval_nltok_pilot.py \
    --ckpt "$EXP_DIR" \
    --tokenizer "$TOK_DIR" \
    --ref-nl1f-tokenizer "$REF_TOK" \
    --raw-val-dir data/nltok_pilot_128k/raw_val \
    --tc-loop-audit \
    "${FM_ARGS[@]}" \
    --out "$EVAL_ISODATA"
fi

rm -rf "${ISO_DIR}/checkpoints" "${RUN_DIR}/checkpoints"
echo "[${RUN_NAME}] Completed all 280M training & evaluations; pruned optimizer checkpoints (kept final_extra.pt)."
