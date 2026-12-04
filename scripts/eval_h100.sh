#!/usr/bin/env bash
# E0 evaluation suite for one decayed model on a cloud GPU, inside the P6 queue (TASK_P6_E1 §3.4):
#   scripts/eval_h100.sh <run> <seed> <size_label>      e.g. scripts/eval_h100.sh baseline_s1_d2p5B 1 2p5B
#   1. loader check: the BF16 HF export in our model, packed protocol on the three *_small sets, vs the trainer's
#      last validation (FP32 weights)
#   2. per-document validation, full size: val_fwe, val_fwe_clean, val_cosmo, val_web_raw
#   3. packed validation, full size, same four sets, + frequency deciles (val_fwe), ECE (val_fwe_small), val_long
#   4. benchmarks: lm-evaluation-harness, the same 8 tasks and settings as seed 0 (batch size 16)
# Outputs: runs/_eval_h100/s<seed>/{loadercheck,docval,packed,bench}_<size>.json (+ logs/). runs/ is not touched
# by code syncs; fetch them to reports/eval/s<seed>/h100/ on the Spark. Resumable: existing outputs are skipped.
# Every output records the git commit and environment fingerprint (tcelm.eval.run).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-.venv/bin/python}
RUN=${1:?run}; SEED=${2:?seed}; SIZE=${3:?size label}
OUT=runs/_eval_h100/s$SEED; mkdir -p "$OUT/logs"
EXP=$(for d in runs/$RUN/exports/*_decayed_step*; do [[ -f $d/model.safetensors ]] && echo "${d##*step} $d"; done \
      | sort -n | tail -1 | cut -d' ' -f2)
[[ -n $EXP ]] || { echo "[eval_h100] no decayed export in runs/$RUN/exports" >&2; exit 1; }
SETS=(val_fwe val_fwe_clean val_cosmo val_web_raw)
for s in "${SETS[@]}"; do [[ -f data/val/$s.bin ]] || { echo "[eval_h100] missing data/val/$s.bin" >&2; exit 1; }; done
echo "[eval_h100] $(date -Is) $RUN (seed $SEED, $SIZE): $EXP"
ev() {  # ev <out.json> <mode> [args...]
  local out=$1; shift
  [[ -f $out ]] && { echo "[eval_h100] skip $out (exists)"; return 0; }
  local log=$OUT/logs/$(basename "$out" .json).log t0=$SECONDS
  echo "[eval_h100] $(date -Is) start $out"
  "$PY" -m tcelm.eval.run "$@" --out "$out" > "$log" 2>&1 || { echo "[eval_h100] FAILED $out:"; tail -20 "$log"; return 1; }
  echo "[eval_h100] $(date -Is) done $out in $(( (SECONDS - t0) / 60 )) min"
}
ev "$OUT/loadercheck_$SIZE.json" internal --ckpt "$EXP" --sets val_fwe_small val_cosmo_small val_web_raw_small \
   --no-long --no-ece --no-freq --compile || exit 1
"$PY" - "$OUT/loadercheck_$SIZE.json" "runs/$RUN/metrics.jsonl" <<'EOF' || exit 1
import json, sys
res = json.load(open(sys.argv[1]))
last = [r for r in map(json.loads, open(sys.argv[2])) if any(k.startswith("val/") for k in r)][-1]
cmp = {s: {"export": v["loss"], "trainer": last.get(f"val/{s}/loss"),
           "diff": v["loss"] - last[f"val/{s}/loss"] if last.get(f"val/{s}/loss") is not None else None}
       for s, v in res["sets"].items()}
res["vs_trainer_last_val"] = {"step": last["step"], "sets": cmp,
                              "max_abs_diff": max(abs(c["diff"]) for c in cmp.values() if c["diff"] is not None)}
json.dump(res, open(sys.argv[1], "w"), indent=2)
print("[eval_h100] loader check vs trainer (step %d): max |diff| %.2e" % (last["step"], res["vs_trainer_last_val"]["max_abs_diff"]))
EOF
ev "$OUT/docval_$SIZE.json" docval --ckpt "$EXP" --sets "${SETS[@]}" --batch-tokens 65536 || exit 1
ev "$OUT/packed_$SIZE.json" internal --ckpt "$EXP" --sets "${SETS[@]}" --micro 8 --compile || exit 1
# exports whose forward HF cannot reproduce (tcelm_export.json "hf_complete": false, e.g. the A-1 context register)
# run the same lm-eval tasks through our model code (D-058); HF-complete exports keep the HF path
if "$PY" -c "import json,sys; sys.exit(0 if json.load(open('$EXP/tcelm_export.json')).get('hf_complete', True) else 1)"; then
  ev "$OUT/bench_$SIZE.json" bench --model "$EXP" --batch-size 16 || exit 1
else
  ev "$OUT/bench_$SIZE.json" bench-internal --model "$EXP" --batch-size 16 || exit 1
fi
echo "[eval_h100] $(date -Is) $RUN complete"
