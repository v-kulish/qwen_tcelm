#!/usr/bin/env bash
# P6 queue job 0 (TASK_P6_E1 §3.2), on the cloud VM:
#   (a) HF exports from seed 0's full checkpoints at steps 1,907, 3,815 and 7,629 (the branch points and the end of
#       the stable phase), unless an export at exactly that step exists. The 1B-interval exports land on
#       round(k * 1e9 / 2^20), i.e. 1907 (2B), 3815 (4B) and 7629 (8B), so normally all three exist already.
#   (b) the H100 evaluation suite (scripts/eval_h100.sh) on seed 0's decayed 2.5B, 5B and 10B models.
#   (c) syncing the stable-phase exports to the Spark is pulled from the Spark side (cloud/nebius/fetch.sh).
# Resumable: every piece skips finished outputs.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-.venv/bin/python}
for step in 1907 3815 7629; do
  ck=runs/baseline_s0/checkpoints/step_$(printf %06d $step)
  [[ -f $ck/COMPLETE ]] || { echo "[job0] missing checkpoint $ck" >&2; exit 1; }
  out=$(ls -d runs/baseline_s0/exports/*_step$(printf %06d $step) 2>/dev/null | head -1 || true)
  if [[ -n $out && -f $out/model.safetensors ]]; then echo "[job0] export exists: $out"; continue; fi
  tok=$("$PY" -c "print(f'{$step * 1048576 / 1e9:.4g}')")
  out=runs/baseline_s0/exports/${tok}B_stable_step$(printf %06d $step)
  echo "[job0] $(date -Is) export $ck -> $out"
  "$PY" - "$ck" "$out" "$step" <<'EOF'
import sys
from tcelm.eval.export_hf import export
ck, out, step = sys.argv[1], sys.argv[2], int(sys.argv[3])
export(ck, out, extra_meta={"step": step, "tokens": step * 1048576, "phase": "stable", "run": "baseline_s0"})
EOF
done
scripts/eval_h100.sh baseline_s0_d2p5B 0 2p5B
scripts/eval_h100.sh baseline_s0_d5B 0 5B
scripts/eval_h100.sh baseline_s0 0 10B
echo "[job0] $(date -Is) done"
