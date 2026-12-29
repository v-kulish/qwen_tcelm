#!/usr/bin/env bash
# Berzelius Hopper SLURM job for Phase 0 Eval-Only Latent Reasoning & Dynamic-Clock Probes (~0.15 GPU-h).
# Runs Probes 0A (latent manifold readiness), 0B (surprisal-boundary alignment), and 0C (Item 1 chunk beam search)
# directly on completed Stage H1 280M x 6B exports (B1, TC-H3, TC-C1, TC-H2).
#
#SBATCH --job-name=p0-latent-probes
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
RUNS_DIR="${TCELM_RUNS_DIR:-$SELLMA_USER_DIR/runs}"
OUT_DIR="${RUNS_DIR}/reports_phase0_latent_probes"
PYTHON="${PYTHON:-$REPO/.venv/bin/python}"

cd "$REPO"
mkdir -p "$OUT_DIR"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_MODE=offline
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

B1_EXP=$(ls -dt "${RUNS_DIR}/naiss_280m_6b_b1_s0/exports/final_"* | head -n 1)
H3_EXP=$(ls -dt "${RUNS_DIR}/naiss_280m_6b_tc_h3_s0/exports/final_"* | head -n 1)
C1_EXP=$(ls -dt "${RUNS_DIR}/naiss_280m_6b_tc_c1_s0/exports/final_"* | head -n 1)
H2_EXP=$(ls -dt "${RUNS_DIR}/naiss_280m_6b_tc_h2_s0/exports/final_"* | head -n 1)

echo "[p0-probes] host=$(hostname) job=${SLURM_JOB_ID:-local} git=$(git rev-parse --short HEAD)"
echo "[p0-probes] B1=$B1_EXP"
echo "[p0-probes] TC-H3=$H3_EXP"
echo "[p0-probes] TC-C1=$C1_EXP"
echo "[p0-probes] TC-H2=$H2_EXP"

CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/phase1/eval_phase0_latent_probes.py \
  --b1 "$B1_EXP" \
  --tc-h3 "$H3_EXP" \
  --tc-c1 "$C1_EXP" \
  --tc-h2 "$H2_EXP" \
  --val-dir data/val \
  --out "${OUT_DIR}/phase0_latent_probes_280m.json"
