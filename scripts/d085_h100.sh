#!/usr/bin/env bash
# The D-085 checks on the H100 (planner's task 2026-12-09 evening §2, job 1; owner: every GPU job on the H100 while the
# Spark GPU is reserved). Run from a separate checkout on the VM (/mnt/tcelm/code_d085), never from the training tree
# (/mnt/tcelm/repo stays at f587e35 until these pass). Both sides of every comparison are computed on the H100:
#   scripts/d085_h100.sh compat      the compatibility check against d33a87e (20 train configs, 5 exports, 7 evals = 32)
#   scripts/d085_h100.sh smoke_e2    20 steps of the E2 H3 smoke with clip_aux and fp32_scan on (grad_norm_aux logged)
#   scripts/d085_h100.sh smoke_swe   20 steps of the swe 0.5B smoke on A_128k with log_doc_masked_flops on
#   scripts/d085_h100.sh mp_repro    swe_blimp, registered scoring, on A s0's export: the Stage-1 code (efce81e, which
#                                    scored A s0 on the Spark) against this checkout's defaults, both on the H100; item
#                                    for item. The Spark's (GB10) numbers are compared too, under D-086's device rule.
# Outputs: $TCELM_RUNS/_d085_h100/ (default /mnt/tcelm/repo/runs). Each job is skipped when its result exists.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-.venv/bin/python}
export PYTHONPATH=$PWD/src TOKENIZERS_PARALLELISM=false
RUNS=${TCELM_RUNS:-/mnt/tcelm/repo/runs}
OUT=$RUNS/_d085_h100; mkdir -p "$OUT"
"$PY" -c "import sys, tcelm; sys.exit(0 if tcelm.__file__.startswith('$PWD/src/') else 'tcelm from ' + tcelm.__file__)" || exit 1
[[ -z $(git status --porcelain -- src configs scripts) ]] || { echo "[d085] checkout not clean" >&2; exit 1; }
REV=$(git rev-parse --short HEAD)
job=${1:?job}
echo "[d085] $(date -Is) $job on $REV ($(nvidia-smi --query-gpu=name --format=csv,noheader | head -1))"
case $job in
  compat)
    [[ -f $OUT/compat_d085_h100.json ]] && { echo "[d085] skip compat (exists)"; exit 0; }
    rm -rf runs/_compat/train runs/_compat/export runs/_compat/eval
    "$PY" scripts/compat_check.py --old d33a87e --out "$OUT/compat_d085_h100.json.tmp" || rc=$?
    [[ -f $OUT/compat_d085_h100.json.tmp ]] || exit 1
    mv "$OUT/compat_d085_h100.json.tmp" "$OUT/compat_d085_h100.json"
    "$PY" - "$OUT/compat_d085_h100.json" <<'EOF'
import json, sys
r = json.load(open(sys.argv[1]))
cells = [(p, k, v.get("pass")) for p in ("train", "export", "eval") for k, v in r.get(p, {}).items() if isinstance(v, dict)]
ok = sum(1 for c in cells if c[2] is True)
print(f"[d085] compat: {ok} / {len(cells)} pass; failing or missing: {[c[:2] for c in cells if c[2] is not True]}")
sys.exit(0 if cells and ok == len(cells) else 1)
EOF
    ;;
  smoke_e2|smoke_swe)
    if [[ $job == smoke_e2 ]]; then cfg=configs/train/e2/smoke_d085_fixes.yaml; run=e2_smoke_d085_fixes; field=grad_norm_aux
    else cfg=configs/train/swe/smoke_d085_a128.yaml; run=swe_smoke_d085_a128; field=mfu_doc_masked; fi
    [[ -f $OUT/$run.check.json ]] && { echo "[d085] skip $job (exists)"; exit 0; }
    rm -rf "runs/_smoke/$run"
    "$PY" -m tcelm.train.trainer --config "$cfg" run.out_dir=runs/_smoke || exit 1
    mkdir -p "$OUT/$run"; cp runs/_smoke/$run/{metrics.jsonl,config.resolved.yaml} runs/_smoke/$run/env_step*.json "$OUT/$run/"
    "$PY" scripts/d085_smoke_check.py "runs/_smoke/$run" "$field" > "$OUT/$run.check.json.tmp" || { cat "$OUT/$run.check.json.tmp"; exit 1; }
    mv "$OUT/$run.check.json.tmp" "$OUT/$run.check.json"; cat "$OUT/$run.check.json"
    ;;
  mp_repro)
    [[ -f $OUT/mp_repro.json ]] && { echo "[d085] skip mp_repro (exists)"; exit 0; }
    EXP=runs/swe_A128_s0_d25/exports/final_2.47883B_decayed_step002364
    OLD=efce81e; WT=runs/_mp_old_$OLD
    [[ -d $WT ]] || git worktree add --detach "$WT" "$OLD" || exit 1
    for side in old new; do
      src=$PWD/src; [[ $side == old ]] && src=$PWD/$WT/src
      o=$OUT/mp_${side}_swe_A128_s0_d25_swe_blimp
      [[ -f $o.json ]] && continue
      PYTHONPATH=$src "$PY" -c "import sys, tcelm; sys.exit(0 if tcelm.__file__.startswith('$src/') else 'tcelm from ' + tcelm.__file__)" || exit 1
      PYTHONPATH=$src "$PY" -m tcelm.eval.minimal_pairs --model "$EXP" --set swe_blimp --out "$o.json.tmp" \
        --per-item "$o.items.jsonl.gz" > "$o.log" 2>&1 || { tail -20 "$o.log"; exit 1; }
      mv "$o.json.tmp" "$o.json"
    done
    "$PY" - "$OUT" "$RUNS/_swe_bench/stage1/swe_A128_s0_d25_swe_blimp" <<'EOF'
import gzip, json, sys
from pathlib import Path
out, spark = Path(sys.argv[1]), sys.argv[2]
KEYS = ["all", "overall", "categories", "groups", "excluded", "resumption_per_byte"]
def load(p):
    j = json.load(open(p + ".json"))
    items = {r["id"]: r for r in map(json.loads, gzip.open(p + ".items.jsonl.gz", "rt"))}
    return j, items
o, oi = load(str(out / "mp_old_swe_A128_s0_d25_swe_blimp"))
n, ni = load(str(out / "mp_new_swe_A128_s0_d25_swe_blimp"))
res = {"old_code": "efce81e (Stage 1, scored A s0 on the Spark)", "device": "H100",
       "summaries_identical": all(o[k] == n[k] for k in KEYS),
       "items_identical": oi.keys() == ni.keys() and all(
           all(oi[i][f] == ni[i][f] for f in ("lp_good", "lp_bad", "ntok_good", "ntok_bad", "bytes_good", "bytes_bad",
                                              "correct")) for i in oi),
       "n_items": len(ni), "all": n["all"], "overall": n["overall"]}
if Path(spark + ".items.jsonl.gz").exists():  # the Spark (GB10) result: D-086's device rule
    s, si = load(spark)
    d = [max(abs(ni[i]["lp_good"] - si[i]["lp_good"]), abs(ni[i]["lp_bad"] - si[i]["lp_bad"])) for i in si]
    flips = sum(ni[i]["correct"] != si[i]["correct"] for i in si)
    res["vs_spark"] = {"tokens_identical": all(ni[i]["ntok_good"] == si[i]["ntok_good"] and
                                               ni[i]["ntok_bad"] == si[i]["ntok_bad"] for i in si),
                       "max_abs_lp_diff": max(d), "correct_flips": flips,
                       "spark_all": s["all"], "spark_overall": s["overall"]}
res["pass"] = bool(res["summaries_identical"] and res["items_identical"])
json.dump(res, open(out / "mp_repro.json", "w"), indent=1)
print(json.dumps(res, indent=1))
sys.exit(0 if res["pass"] else 1)
EOF
    ;;
  *) echo "unknown job $job" >&2; exit 2 ;;
esac
