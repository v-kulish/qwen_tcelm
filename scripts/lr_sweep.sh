#!/usr/bin/env bash
# P4: peak-LR sweep (1B tokens each, WSD 20% decay, seed 0), then reports/lr_sweep.md.
#   scripts/lr_sweep.sh                 # 1e-3 2e-3 4e-3 (+ one point beyond the edge if the best is at an edge)
#   LRS="1e-3 2e-3 4e-3" scripts/lr_sweep.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-.venv/bin/python}
LRS=${LRS:-"1e-3 2e-3 4e-3"}
run_point(){ local lr=$1
  if [[ -f runs/sweep_lr$lr/checkpoints/step_000954/COMPLETE ]]; then echo "lr $lr done"; return; fi
  if [[ -d runs/sweep_lr$lr ]]; then scripts/launch.sh configs/train/sweep/lr_$lr.yaml --resume auto
  else scripts/launch.sh configs/train/sweep/lr_$lr.yaml; fi
  $PY -m tcelm.eval.run internal --ckpt runs/sweep_lr$lr/checkpoints/step_000954 \
      --out runs/sweep_lr$lr/eval_final.json --sets val_fwe --no-long --no-ece --no-freq
}
for lr in $LRS; do run_point $lr; done
# edge rule: if the best is the smallest/largest point, add one more point beyond it (factor 2)
NEXT=$($PY -m tcelm.eval.lr_sweep_report --lrs $LRS --print-next)
if [[ -n "$NEXT" ]]; then
  [[ -f configs/train/sweep/lr_$NEXT.yaml ]] || sed "s/peak_lr: .*/peak_lr: $NEXT/; s/name: sweep_lr.*/name: sweep_lr$NEXT}/" \
      configs/train/sweep/lr_1e-3.yaml > configs/train/sweep/lr_$NEXT.yaml
  run_point $NEXT; LRS="$LRS $NEXT"
fi
$PY -m tcelm.eval.lr_sweep_report --lrs $LRS --write
