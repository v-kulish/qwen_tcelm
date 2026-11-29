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
# the export of the last step: named "final_<tokens>B_..." unless that step is already on the export schedule
# (export_every_tokens), as it is here (0.3B), in which case the scheduled name is used
EXPORT=$(ls -d $R/exports/*_step000286 | tail -1)
if [[ $STAGE == all || $STAGE == D ]]; then
  TCELM_T7_CKPT=$FINAL $PY -m pytest tests/test_t7_hf_export.py -q -p no:cacheprovider | tail -2
fi
if [[ $STAGE == all || $STAGE == E ]]; then
  # each eval runs under scripts/memguard.sh (D-024) and is skipped if its output already exists
  ev(){ local out=$1; shift; [[ -f $out ]] && { echo "have $out"; return; }
        scripts/memguard.sh $PY -m tcelm.eval.run "$@" --out "$out"; }
  ev reports/smoke/eval_internal.json internal --ckpt $FINAL --max-tokens 2000000 --max-long-windows 64
  ev reports/smoke/eval_doc.json docval --ckpt $FINAL --max-docs 500 \
     --sets val_fwe_small val_cosmo_small val_web_raw_small
  ev reports/smoke/eval_doc_hfexport.json hfval --model "$EXPORT" --max-docs 500 \
     --sets val_fwe_small val_cosmo_small val_web_raw_small
  ev reports/smoke/eval_doc_smollm2_135m.json hfval --model HuggingFaceTB/SmolLM2-135M --max-docs 500 \
     --sets val_fwe_small val_cosmo_small val_web_raw_small
  ev reports/smoke/bench_export.json bench --model "$EXPORT" --limit 200
  ev reports/smoke/bench_smollm2_135m.json bench --model HuggingFaceTB/SmolLM2-135M --limit 200
fi
echo "smoke stage $STAGE done"
