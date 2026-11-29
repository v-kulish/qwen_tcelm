#!/usr/bin/env bash
# P3 smoke run (~300M tokens, production model + batch, real data), full pipeline:
#   A  train 0 -> 120 (ckpts 50, 100[milestone], 120), then stop ("kill")
#   B  resume at 120 with a different micro-batch split (8 -> 4) and run to 286 (val, WSD decay, final export)
#   C  decay branch from step 100 over 25 steps (-> 125), export
#   D  T7 HF parity on the trained final checkpoint (loads the export in transformers)
#   E  evaluation suite on the final checkpoint + lm-eval harness on the HF export (limited samples),
#      and the same on the SmolLM2-135M reference
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-.venv/bin/python}
R=runs/smoke
STAGE=${1:-all}
mkdir -p reports/smoke
if [[ $STAGE == all || $STAGE == A ]]; then
  [[ -d $R ]] && { echo "$R exists; move it away first"; exit 1; }
  scripts/launch.sh configs/train/smoke.yaml data.micro_batch_seqs=8 train.stop_after_steps=120
fi
if [[ $STAGE == all || $STAGE == B ]]; then
  scripts/launch.sh configs/train/smoke.yaml --resume $R/checkpoints/step_000120 data.micro_batch_seqs=4
fi
if [[ $STAGE == all || $STAGE == C ]]; then
  scripts/launch.sh configs/train/branches/smoke_decay.yaml --resume $R/checkpoints/step_000100
fi
FINAL=$R/checkpoints/step_000286
EXPORT=$(ls -d $R/exports/final_* | tail -1)
if [[ $STAGE == all || $STAGE == D ]]; then
  TCELM_T7_CKPT=$FINAL $PY -m pytest tests/test_t7_hf_export.py -q -p no:cacheprovider | tail -2
fi
if [[ $STAGE == all || $STAGE == E ]]; then
  $PY -m tcelm.eval.run internal --ckpt $FINAL --out reports/smoke/eval_internal.json --max-tokens 2000000 \
      --max-long-windows 64
  $PY -m tcelm.eval.run docval --ckpt $FINAL --out reports/smoke/eval_doc.json --max-docs 500 \
      --sets val_fwe_small val_cosmo_small val_web_raw_small
  $PY -m tcelm.eval.run hfval --model "$EXPORT" --out reports/smoke/eval_doc_hfexport.json --max-docs 500 \
      --sets val_fwe_small val_cosmo_small val_web_raw_small
  $PY -m tcelm.eval.run hfval --model HuggingFaceTB/SmolLM2-135M --out reports/smoke/eval_doc_smollm2_135m.json \
      --max-docs 500 --sets val_fwe_small val_cosmo_small val_web_raw_small
  $PY -m tcelm.eval.run bench --model "$EXPORT" --out reports/smoke/bench_export.json --limit 200
  $PY -m tcelm.eval.run bench --model HuggingFaceTB/SmolLM2-135M --out reports/smoke/bench_smollm2_135m.json --limit 200
fi
echo "smoke stage $STAGE done"
