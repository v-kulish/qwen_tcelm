#!/usr/bin/env bash
# swe benchmarks and minimal pairs for one decayed export on the H100 (D-086), run from the VM's eval checkout
# (/mnt/tcelm/evalcode), not from the training tree (/mnt/tcelm/repo, which stays at Stage 1's commit, D-085):
#   scripts/swe_bench_h100.sh <run> <job>...      e.g. scripts/swe_bench_h100.sh swe_A128_s2_d25 k0 k5 mp mpend gate cal
# Jobs (commands and settings as the Spark's, configs/queues/spark.queue: batch 16, float32 log-softmax, per-item):
#   k0 / k5   the Swedish task set (swe_bench + swe_bench_extra), zero- / five-shot
#   mp        swe_blimp and DaLAJ pairs, the registered scoring (a lone EOS before each sentence)
#   mpend     the end-token re-scores: swe_blimp and DaLAJ pairs with EOS after, swe_blimp with "." + EOS
#   gate      Stage 2's gated scoring (prereg amendment 3): "Här är en mening." before, "." only where neither sentence
#             ends in . ! ?, then EOS
#   cal       calibrated k = 0 label-word scores (scripts/swe_label_calibration.py); per-item k = 0 file of this device
#             if present, else the Spark's copy in $RUNS/_swe_bench/stage1
# The export is read from $TCELM_RUNS (default /mnt/tcelm/repo/runs); outputs go to $TCELM_RUNS/_swe_bench/h100/.
# Each output is skipped if it exists, so the job is resumable inside the queue.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-.venv/bin/python}
export PYTHONPATH=$PWD/src${PYTHONPATH:+:$PYTHONPATH}
RUNS=${TCELM_RUNS:-/mnt/tcelm/repo/runs}
RAW=${TCELM_SWE_RAW:-data/raw_decontam}
RUN=${1:?run}; shift
EXP=$(for d in "$RUNS/$RUN"/exports/*_decayed_step*; do [[ -f $d/model.safetensors ]] && echo "${d##*step} $d"; done \
      | sort -n | tail -1 | cut -d' ' -f2)
[[ -n $EXP ]] || { echo "[h100_bench] no decayed export in $RUNS/$RUN/exports" >&2; exit 1; }
"$PY" -c "import sys, tcelm; sys.exit(0 if tcelm.__file__.startswith('$PWD/src/') else 'tcelm from ' + tcelm.__file__)" || exit 1
OUT=$RUNS/_swe_bench/h100; mkdir -p "$OUT/logs"
echo "[h100_bench] $(date -Is) $RUN: $EXP (code $(git rev-parse --short HEAD), jobs: $*)"
step() {  # step <out.json> <command...>
  local out=$1; shift
  [[ -f $out ]] && { echo "[h100_bench] skip $out (exists)"; return 0; }
  local log=$OUT/logs/$(basename "$out" .json).log t0=$SECONDS
  "$@" > "$log" 2>&1 || { echo "[h100_bench] FAILED $out:"; tail -20 "$log"; return 1; }
  echo "[h100_bench] $(date -Is) done $out in $(( SECONDS - t0 )) s"
}
B="--include-path src/tcelm/eval/swe_bench --batch-size 16 --softmax-dtype float32"
for job in "$@"; do
  case $job in
    k0|k5)
      fs=(); [[ $job == k5 ]] && fs=(--num-fewshot 5)
      step "$OUT/${RUN}_$job.json" "$PY" -m tcelm.eval.run bench --model "$EXP" --tasks swe_bench swe_bench_extra "${fs[@]}" \
        $B --out "$OUT/${RUN}_$job.json" --per-item "$OUT/${RUN}_$job.items.jsonl.gz" || exit 1 ;;
    mp|mpend|gate)
      case $job in
        mp) specs=(swe_blimp:none dalaj_pairs:none) ;;
        mpend) specs=(swe_blimp:eos dalaj_pairs:eos swe_blimp:period) ;;
        gate) specs=(swe_blimp:pair dalaj_pairs:pair) ;;
      esac
      for v in "${specs[@]}"; do
        s=${v%:*}; e=${v#*:}; args=(--end "$e"); name=${RUN}_$s
        case $e in none) ;; pair) args+=(--prefix "Här är en mening."); name+=_gated ;; *) name+=_end-$e ;; esac
        [[ $s == dalaj_pairs ]] && args+=(--raw "$RAW")
        step "$OUT/$name.json" "$PY" -m tcelm.eval.minimal_pairs --model "$EXP" --set "$s" "${args[@]}" \
          --out "$OUT/$name.json" --per-item "$OUT/$name.items.jsonl.gz" || exit 1
      done ;;
    cal)
      src=$OUT; [[ -f $OUT/${RUN}_k0.items.jsonl.gz ]] || src=$RUNS/_swe_bench/stage1
      step "$OUT/${RUN}_k0_calibrated.json" "$PY" scripts/swe_label_calibration.py --model "$EXP" \
        --items "$src/${RUN}_k0.items.jsonl.gz" --registered "$src/${RUN}_k0.json" \
        --out "$OUT/${RUN}_k0_calibrated.json" || exit 1 ;;
    *) echo "[h100_bench] unknown job $job" >&2; exit 2 ;;
  esac
done
echo "[h100_bench] $(date -Is) $RUN complete"
