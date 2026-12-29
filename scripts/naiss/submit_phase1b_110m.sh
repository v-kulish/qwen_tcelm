#!/usr/bin/env bash
# Submit the 6-arm Phase 1B 110M x 2B Two-Clock & Latent Reasoning micro-screen on NAISS Hopper.
# Each arm runs on 1x H200 (~1.1-1.4h wall, ~7.5-8.5 GPU-h total across all 6 arms).
set -euo pipefail

SELLMA_USER_DIR="${SELLMA_USER_DIR:-/proj/sellma/users/x_vadku}"
EVAL_DIR="${SELLMA_USER_DIR}/runs/reports_naiss_phase1b_110m"
mkdir -p "$EVAL_DIR" "${SELLMA_USER_DIR}/logs"

submit_one() {
  local jname="$1"
  local cfg="$2"
  echo "[submit] $jname -> $cfg"
  sbatch \
    --gpus=1 \
    --time=02:30:00 \
    --job-name="$jname" \
    --export="ALL,TCELM_EVAL_DIR=${EVAL_DIR}" \
    scripts/naiss/hopper_submit.sbatch "$cfg"
}

submit_one p1b-110m-b1    configs/train/phase1/naiss_110m_2b_b1.yaml
submit_one p1b-110m-tcc1  configs/train/phase1/naiss_110m_2b_tc_c1.yaml
submit_one p1b-110m-loop  configs/train/phase1/naiss_110m_2b_tc_c1_loop.yaml
submit_one p1b-110m-pyr   configs/train/phase1/naiss_110m_2b_tc_pyr.yaml
submit_one p1b-110m-dyn   configs/train/phase1/naiss_110m_2b_tc_dyn.yaml
submit_one p1b-110m-fm    configs/train/phase1/naiss_110m_2b_tc_c1_fm.yaml

squeue -u "$USER" -o '%.10i %.14j %.4t %.10M %.10l %.12N %R'
