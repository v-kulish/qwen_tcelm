#!/usr/bin/env bash
# swe screen evaluation for one decayed export on the H100, inside a Stage queue (docs/prereg/swe_stage1.md §3-4):
#   scripts/swe_eval_h100.sh <run>       e.g. scripts/swe_eval_h100.sh swe_A128_s0_d25
#   1. loader check: the BF16 export in our model, packed protocol on val_small, vs the trainer's last validation
#   2. per-document validation (the verdict protocol) on the full frozen val and val_sv, then the per-language,
#      old-Swedish and genre subsets; docval re-encodes the first 200 documents of each set and refuses to run if the
#      stream's tokenizer does not reproduce the packed tokens (exact bytes)
#   3. packed validation on val (frequency deciles from the stream's own counts) and ECE on val_small
# Benchmarks (the Swedish task set) run separately once the path is validated on A s0's export (addendum §4).
# Outputs: runs/_eval_swe/<run>/{loadercheck,docval,docval_sub,packed}.json (+ logs/); resumable (existing outputs
# are skipped). Data: the run's own val_dir (data/swe/frozen/eval/<tokenizer>).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-.venv/bin/python}
RUN=${1:?run}
OUT=runs/_eval_swe/$RUN; mkdir -p "$OUT/logs"
EXP=$(for d in runs/$RUN/exports/*_decayed_step*; do [[ -f $d/model.safetensors ]] && echo "${d##*step} $d"; done \
      | sort -n | tail -1 | cut -d' ' -f2)
[[ -n $EXP ]] || { echo "[swe_eval] no decayed export in runs/$RUN/exports" >&2; exit 1; }
VDIR=$("$PY" -c "from tcelm.config import load_config; print(load_config('runs/$RUN/config.resolved.yaml').data.val_dir)")
PRIMARY=(val val_sv)
SUB=(val_da val_nb val_nn val_is val_de val_en val_sv_old val_genre_web val_genre_news val_genre_blog_forum
     val_genre_admin_legal val_genre_reference val_genre_academic val_genre_fiction val_genre_unk)
for s in "${PRIMARY[@]}" "${SUB[@]}" val_small; do [[ -f $VDIR/$s.bin ]] || { echo "[swe_eval] missing $VDIR/$s.bin" >&2; exit 1; }; done
echo "[swe_eval] $(date -Is) $RUN: $EXP (val $VDIR)"
ev() {  # ev <out.json> <mode> [args...]
  local out=$1; shift
  [[ -f $out ]] && { echo "[swe_eval] skip $out (exists)"; return 0; }
  local log=$OUT/logs/$(basename "$out" .json).log t0=$SECONDS
  echo "[swe_eval] $(date -Is) start $out"
  "$PY" -m tcelm.eval.run "$@" --out "$out" > "$log" 2>&1 || { echo "[swe_eval] FAILED $out:"; tail -20 "$log"; return 1; }
  echo "[swe_eval] $(date -Is) done $out in $(( (SECONDS - t0) / 60 )) min"
}
ev "$OUT/loadercheck.json" internal --ckpt "$EXP" --sets val_small --no-long --no-ece --no-freq --compile || exit 1
"$PY" - "$OUT/loadercheck.json" "runs/$RUN/metrics.jsonl" <<'EOF' || exit 1
import json, sys
res = json.load(open(sys.argv[1]))
last = [r for r in map(json.loads, open(sys.argv[2])) if any(k.startswith("val/") for k in r)][-1]
cmp = {s: {"export": v["loss"], "trainer": last.get(f"val/{s}/loss"),
           "diff": v["loss"] - last[f"val/{s}/loss"] if last.get(f"val/{s}/loss") is not None else None}
       for s, v in res["sets"].items()}
res["vs_trainer_last_val"] = {"step": last["step"], "sets": cmp,
                              "max_abs_diff": max(abs(c["diff"]) for c in cmp.values() if c["diff"] is not None)}
json.dump(res, open(sys.argv[1], "w"), indent=2)
print("[swe_eval] loader check vs trainer (step %d): max |diff| %.2e" % (last["step"], res["vs_trainer_last_val"]["max_abs_diff"]))
EOF
ev "$OUT/docval.json" docval --ckpt "$EXP" --sets "${PRIMARY[@]}" --batch-tokens 65536 --check-docs 200 || exit 1
ev "$OUT/docval_sub.json" docval --ckpt "$EXP" --sets "${SUB[@]}" --batch-tokens 65536 --check-docs 50 || exit 1
ev "$OUT/packed.json" internal --ckpt "$EXP" --sets val --micro 8 --compile --no-long || exit 1
echo "[swe_eval] $(date -Is) $RUN complete"
