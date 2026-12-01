#!/usr/bin/env bash
# E0 evaluation suite on the Spark (TASK §8.1) for one seed's decayed models (2.5B, 5B, 10B) and the SmolLM2
# references, ordered by value so a stopped run still leaves the most useful results:
#   1. parity: per-document val on the 10B export via our model and via transformers (500 docs, *_small sets)
#   2. benchmarks (lm-evaluation-harness, zero-shot, full task sets) on all five models
#   3. per-document val, full-size sets, on all five models (the protocol comparable across models)
#   4. packed val (training protocol), full-size sets, + frequency deciles, ECE and the val_long curve (ours)
# Usage: scripts/eval_e0.sh [seed]     (log: runs/_eval_e0_s<seed>.log when started as below)
#   setsid nohup scripts/eval_e0.sh 0 > runs/_eval_e0_s0.log 2>&1 &
# Resumable: an eval whose output JSON exists is skipped. Every eval runs under scripts/memguard.sh (D-024).
# Our models load from the HF exports (BF16), so no training checkpoint is needed on the Spark.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-.venv/bin/python}
SEED=${1:-0}
OUT=reports/eval/s$SEED
REF=reports/eval/ref
mkdir -p "$OUT/logs" "$REF/logs"
S135=(--model HuggingFaceTB/SmolLM2-135M --revision 93efa2f097d58c2a74874c7e644dbc9b0cee75a2)
S360=(--model HuggingFaceTB/SmolLM2-360M --revision f8027fd0eaeea54caa13c31d31b9fdc459c38b49)  # = tokenizer pin

# decayed export (highest step) and resolved config of each run; the config falls back to the committed record
declare -A RUN=([2p5B]=baseline_s${SEED}_d2p5B [5B]=baseline_s${SEED}_d5B [10B]=baseline_s${SEED})
declare -A REC=([2p5B]=branch_d2p5B [5B]=branch_d5B [10B]=run)
declare -A EXP CFG
for m in 2p5B 5B 10B; do
  r=${RUN[$m]}
  EXP[$m]=$(for d in runs/$r/exports/*_decayed_step*; do [[ -f $d/model.safetensors ]] && echo "${d##*step} $d"; done \
            | sort -n | tail -1 | cut -d' ' -f2)
  [[ -n ${EXP[$m]} ]] || { echo "no decayed export in runs/$r/exports"; exit 1; }
  CFG[$m]=runs/$r/config.resolved.yaml
  [[ -f ${CFG[$m]} ]] || CFG[$m]=reports/baseline_s$SEED/${REC[$m]}/config.resolved.yaml
  [[ -f ${CFG[$m]} ]] || { echo "no config for $r"; exit 1; }
  echo "$m: ${EXP[$m]} (config ${CFG[$m]})"
done

FAILED=0
ev() {  # ev <out.json> <mode> [args...]
  local out=$1; shift
  [[ -f $out ]] && { echo "[$(date '+%F %T')] skip $out (exists)"; return; }
  local log="$(dirname "$out")/logs/$(basename "$out" .json).log" t0=$SECONDS
  echo "[$(date '+%F %T')] start $out ($*)"
  scripts/memguard.sh "$PY" -m tcelm.eval.run "$@" --out "$out" > "$log" 2>&1
  local rc=$?
  if [[ $rc -eq 0 ]]; then
    echo "[$(date '+%F %T')] done  $out in $(( (SECONDS - t0) / 60 )) min"
  else
    FAILED=$((FAILED + 1)); echo "[$(date '+%F %T')] FAILED $out (exit $rc, see $log)"; tail -5 "$log"
  fi
}
ours() { echo --ckpt "${EXP[$1]}" --config "${CFG[$1]}"; }
SMALL=(--sets val_fwe_small val_cosmo_small val_web_raw_small --max-docs 500)

# 1. parity of the two per-document implementations on our 10B export
ev $OUT/parity_docval_10B.json docval $(ours 10B) "${SMALL[@]}"
ev $OUT/parity_hfval_10B.json hfval --model "${EXP[10B]}" "${SMALL[@]}"
# 2. benchmarks
for m in 10B 5B 2p5B; do ev $OUT/bench_$m.json bench --model "${EXP[$m]}"; done
ev $REF/bench_smollm2_135m.json bench "${S135[@]}"
ev $REF/bench_smollm2_360m.json bench "${S360[@]}"
# 3. per-document val, full-size sets
for m in 10B 5B 2p5B; do ev $OUT/docval_$m.json docval $(ours $m); done
ev $REF/docval_smollm2_135m.json hfval "${S135[@]}"
ev $REF/docval_smollm2_360m.json hfval "${S360[@]}"
# 4. packed val, full-size sets, frequency deciles, ECE, val_long curve
for m in 10B 5B 2p5B; do ev $OUT/packed_$m.json internal $(ours $m) --compile; done

echo "[$(date '+%F %T')] all done ($FAILED failed)"
exit $(( FAILED > 0 ))
