#!/usr/bin/env bash
# Submit the 5-arm Phase 1B v2 Fix Pack (110M x 2B) on NAISS Hopper, addressing Phase 0 Probe 0A & 0B catches:
#   - Full-rank isotropy SIGReg+IsoCov+Curv v2 (prevents 4-D carrier collapse, logs live PR)
#   - TC-Dyn v2: min_span=2, 2-layer causal [x_t, x_t - x_{t-1}] gate MLP, 94x faster boundary scan
# Each arm runs on 1x H200 (~1.5-2.0h wall, ~8.5-9.0 GPU-h total across all 5 arms).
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
    --time=03:00:00 \
    --job-name="$jname" \
    --export="ALL,TCELM_EVAL_DIR=${EVAL_DIR}" \
    scripts/naiss/hopper_submit.sbatch "$cfg"
}

submit_one p1b-110m-c1v2    configs/train/phase1/naiss_110m_2b_tc_c1_v2.yaml
submit_one p1b-110m-loopv2  configs/train/phase1/naiss_110m_2b_tc_c1_loop_v2.yaml
submit_one p1b-110m-pyrv2   configs/train/phase1/naiss_110m_2b_tc_pyr_v2.yaml
submit_one p1b-110m-dynv2   configs/train/phase1/naiss_110m_2b_tc_dyn_v2.yaml
submit_one p1b-110m-fmv2    configs/train/phase1/naiss_110m_2b_tc_c1_fm_v2.yaml

squeue -u "$USER" -o '%.10i %.16j %.4t %.10M %.10l %.12N %R'
