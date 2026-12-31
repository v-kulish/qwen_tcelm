#!/usr/bin/env bash
# Berzelius Hopper 4x H200 SLURM job for Phase 2 0.5B x 10B (49,152 clean NL2b-U p=0.05).
#
# Usage (schedule LoopFM K=8 FIRST so it gets priority spot, then B1 simultaneously):
#   sbatch --job-name=p2-0p5b-lpfm8 scripts/naiss/sbatch_phase2_0p5b_arm.sh \
#       configs/train/phase2_nltok/p2_0p5b_10b_49k_loopfm_k8_nl2bu.yaml
#   sbatch --job-name=p2-0p5b-b1    scripts/naiss/sbatch_phase2_0p5b_arm.sh \
#       configs/train/phase2_nltok/p2_0p5b_10b_49k_b1_nl2bu.yaml
#
# Features:
#   - 4x H200 DDP with resume=auto, ckpt_every=500 (~22-26 min), ckpt_keep=4 + milestones
#   - Handles SLURM SIGTERM preemption cleanly (exit 75 -> automatic scontrol requeue)
#   - Preserves final_extra.pt (FM v3 world model) before offline 4-domain core evaluation on GPU 0
#   - Keeps checkpoints intact if cut off early; prunes optimizer states only after clean DONE + eval!
#
#SBATCH --job-name=p2-0p5b-arm
#SBATCH --account=berzelius-2026-377
#SBATCH --gpus=4
#SBATCH --time=14:00:00
#SBATCH --signal=B:TERM@180
#SBATCH --requeue
#SBATCH --output=/proj/sellma/users/x_vadku/logs/slurm_%j_%x.out
#SBATCH --error=/proj/sellma/users/x_vadku/logs/slurm_%j_%x.err

set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <CFG_YAML> [EXTRA_OVERRIDES...]" >&2
  exit 2
fi

CFG="$1"
shift

SELLMA_USER_DIR="${SELLMA_USER_DIR:-/proj/sellma/users/x_vadku}"
if [[ -f "$SELLMA_USER_DIR/env.sh" ]]; then
  source "$SELLMA_USER_DIR/env.sh"
fi

REPO="${TCELM_REPO:-$SELLMA_USER_DIR/pretrain1}"
RUNS_DIR="${TCELM_RUNS_DIR:-$SELLMA_USER_DIR/runs}"
OUT_DIR="${RUNS_DIR}/reports_phase2_0p5b_10b_49k"
PYTHON="${PYTHON:-$REPO/.venv/bin/python}"
SUMMARY_JSON="${REPO}/data/phase2_0p5b_10b_49k/summary.json"
RAW_VAL_DIR="${REPO}/data/phase2_0p5b_10b_raw/raw_val"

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
  echo "[p2-0p5b] ERROR: missing ${SUMMARY_JSON}" >&2
  exit 3
fi

read -r RUN_NAME TOK_DIR TOTAL_STEPS DECAY_START EOS_ID < <("$PYTHON" -c "
import json, sys
from tcelm.config import load_config
cfg = load_config(sys.argv[1])
s = json.load(open(sys.argv[2]))
arm_k = next(iter(s['arms'].keys()))
sc = s['arms'][arm_k]['schedule']
tot = int(sc['target_10b_steps'])
dec = int(sc['target_10b_decay_start'])
print(cfg.run.name, cfg.data.tokenizer, tot, dec, s['eos_id'])
" "$CFG" "$SUMMARY_JSON")

NGPU="${NGPU:-$(nvidia-smi -L | wc -l)}"
RUN_DIR="${RUNS_DIR}/${RUN_NAME}"

find_final_export() {
  ls -1d "$1"/exports/final_* 2>/dev/null | sort | tail -n 1
}

preserve_final_extra() {
  local rdir="$1"
  local latest_extra
  latest_extra=$(ls -1 "${rdir}"/checkpoints/step_*/extra.pt 2>/dev/null | sort | tail -n 1 || true)
  if [[ -n "$latest_extra" && -f "$latest_extra" ]]; then
    cp -f "$latest_extra" "${rdir}/final_extra.pt"
    echo "[${RUN_NAME}] Preserved ${rdir}/final_extra.pt (from ${latest_extra})"
  fi
}

echo "[${RUN_NAME}] host=$(hostname) job=${SLURM_JOB_ID:-local} NGPU=${NGPU} git=$(git rev-parse --short HEAD)"
echo "[${RUN_NAME}] schedule: total_steps=${TOTAL_STEPS}, decay_start=${DECAY_START}, eos=${EOS_ID}, tok=${TOK_DIR}"

# 1. Primary 4x H200 DDP training (resume=auto so monthly cutoff / preemption never loses >500 steps)
if [[ ! -f "${RUN_DIR}/DONE" ]]; then
  set +e
  "$PYTHON" -m torch.distributed.run --standalone --nproc_per_node="$NGPU" \
    -m tcelm.train.trainer \
    --config "$CFG" \
    "run.out_dir=${RUNS_DIR}" \
    "train.total_steps=${TOTAL_STEPS}" \
    "train.decay_start=${DECAY_START}" \
    "run.resume=auto" \
    "$@"
  RC=$?
  set -e
  if [[ "$RC" -eq 75 ]]; then
    echo "[${RUN_NAME}] Preemption checkpoint written (exit 75). Requeuing ${SLURM_JOB_ID:-none}."
    [[ -n "${SLURM_JOB_ID:-}" ]] && scontrol requeue "$SLURM_JOB_ID"
    exit 0
  fi
  if [[ "$RC" -ne 0 ]]; then
    echo "[${RUN_NAME}] Training exited with code $RC (checkpoints preserved in ${RUN_DIR}/checkpoints)" >&2
    exit "$RC"
  fi
else
  echo "[${RUN_NAME}] Already DONE; skipping training."
fi

preserve_final_extra "$RUN_DIR"

# 2. Fast offline Hopper Core 4-Domain Eval on GPU 0 (~4 min)
EVAL_OUT="${OUT_DIR}/${RUN_NAME}_hopper_core.json"
if [[ ! -f "$EVAL_OUT" ]]; then
  EXP_DIR="$(find_final_export "$RUN_DIR")"
  if [[ -z "$EXP_DIR" ]]; then
    echo "[${RUN_NAME}] ERROR: no final export found in ${RUN_DIR}/exports" >&2
    exit 4
  fi
  FM_EXTRA_ARG=()
  if [[ -f "${RUN_DIR}/final_extra.pt" ]]; then
    FM_EXTRA_ARG=(--fm-extra "${RUN_DIR}/final_extra.pt")
  fi
  echo "[${RUN_NAME}] Running Hopper Core 4-Domain Eval: ${EXP_DIR} -> ${EVAL_OUT}"
  CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/phase2/eval_0p5b_extended.py \
    --mode hopper-core \
    --ckpt "$EXP_DIR" \
    --tokenizer "$TOK_DIR" \
    --raw-val-dir "$RAW_VAL_DIR" \
    --eos-id "$EOS_ID" \
    "${FM_EXTRA_ARG[@]}" \
    --out "$EVAL_OUT"
fi

# 3. Only after DONE + clean eval: keep final export & final_extra.pt + latest milestone ckpt, prune redundant optim states
if [[ -f "${RUN_DIR}/DONE" && -f "$EVAL_OUT" ]]; then
  echo "[${RUN_NAME}] Cleaning intermediate optimizer checkpoints (preserving final export + final_extra.pt)..."
  rm -rf "${RUN_DIR}/checkpoints"
fi

echo "[${RUN_NAME}] ALL COMPLETE!"
