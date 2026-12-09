#!/usr/bin/env bash
# The Bm smoke on the H100 (planner's task 2026-12-09 evening §3.6, queue job 2), in the training tree at the commit that
# runs Bm_128k s0. Any failure exits non-zero, so the queue stops before Bm's training starts.
#   scripts/swe_bm_smoke_h100.sh a128 | bm | export | scoring | all
# Pass criteria (fixed before the run, docs/prereg/swe_Bm.md §5):
#   a128     A128's screen config, 20 steps, seed 0: the step-0 batch hash and the initial-parameter fingerprint equal
#            A s0's logged ones (env_step000000.json), the step-309 batch hash equals A s0's resume record
#            (env_step000309.json); loss within 1e-3 and grad norm within 1% of A s0's log at every step (the
#            attention backward is not bitwise deterministic; the compatibility check gets identity only on sdpa_math).
#   bm       Bm128, 20 steps, seed 0: finite losses; step-1 loss within 0.05 of A s0's; median time per step (steps
#            6-19) within 2% of the a128 smoke's (same session, same device). Its final export is the one tested below.
#   export   the export carries Bm's tokenizer directory (tokenizer_swe/, with tokb_lexicon.pkl) with the hand-off's
#            sha256 (frozen/checksums/ADDENDUM_bm.sha256); reloaded, docval on 50 val_small documents passes the
#            tokenizer check (50 / 50 tokens and bytes) with a finite loss; the embedded directory loads as TokBm and
#            encodes the same 50 documents as their packed tokens.
#   scoring  through TokBm: gated minimal pairs on the first 50 swe_blimp pairs, and one benchmark task at k = 5
#            (swe_swesat_synonyms, 50 items), complete with finite scores; the loaded encoder class is recorded.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-.venv/bin/python}
OUT=runs/_bm_smoke; mkdir -p "$OUT/logs"
A0=runs/swe_A128_s0
SMK=(run.out_dir=runs/_smoke train.ckpt_every=0 train.ckpt_milestones=[] train.ckpt_every_minutes=0 train.val_every=0)
[[ -z $(git status --porcelain -- src configs scripts) ]] || { echo "[bm_smoke] tree not clean" >&2; exit 1; }
echo "[bm_smoke] $(date -Is) code $(git rev-parse --short HEAD) $*"
part() {
  case $1 in
    a128)
      [[ -f $OUT/a128.json ]] && return 0
      rm -rf runs/_smoke/swe_smoke_A128_bm
      "$PY" -m tcelm.train.trainer --config configs/train/swe/A128.yaml run.name=swe_smoke_A128_bm "${SMK[@]}" \
        train.stop_after_steps=20 train.export_final=false > "$OUT/logs/a128.log" 2>&1 || { tail -30 "$OUT/logs/a128.log"; return 1; }
      "$PY" - runs/_smoke/swe_smoke_A128_bm "$A0" "$OUT/a128.json" <<'EOF'
import json, sys
from pathlib import Path
from tcelm.config import load_config
from tcelm.data.loader import BatchPlan, SequenceSource, TokenStream
from tcelm.train.trainer import batch_sha256
run, a0, out = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
recs = lambda p: {r["step"]: r for r in map(json.loads, open(p / "metrics.jsonl")) if "loss" in r and "event" not in r}
new, old = recs(run), recs(a0)
e_new, e_old, e309 = (json.load(open(p)) for p in (run / "env_step000000.json", a0 / "env_step000000.json",
                                                    a0 / "env_step000309.json"))
cfg = load_config(str(run / "config.resolved.yaml"))
src, plan = SequenceSource(TokenStream(cfg.data.train_dir), cfg.data.seq_len), BatchPlan(cfg.data.global_batch_seqs)
steps = sorted(new)
dl = {s: abs(new[s]["loss"] - old[s]["loss"]) for s in steps}
dg = {s: abs(new[s]["grad_norm"] - old[s]["grad_norm"]) / old[s]["grad_norm"] for s in steps}
res = {"steps": len(steps), "step0_batch_sha256_equal": e_new["data_check"]["step0_batch_sha256"] == e_old["data_check"]["step0_batch_sha256"],
       "step309_batch_sha256_equal": batch_sha256(src, plan, 309) == e309["data_check"]["start_step_batch_sha256"],
       "init_param_fingerprint_equal": e_new["init_param_fingerprint"] == e_old["init_param_fingerprint"],
       "step1_loss": [new[1]["loss"], old[1]["loss"]], "max_abs_loss_diff": max(dl.values()),
       "max_rel_grad_norm_diff": max(dg.values()), "code": e_new["git"], "a_s0_code": e_old["git"],
       "median_step_time_6_19": sorted(new[s]["step_time"] for s in range(6, 20))[7],
       "a_s0_median_step_time_6_19": sorted(old[s]["step_time"] for s in range(6, 20))[7]}
res["pass"] = bool(res["steps"] == 20 and res["step0_batch_sha256_equal"] and res["step309_batch_sha256_equal"]
                   and res["init_param_fingerprint_equal"] and res["max_abs_loss_diff"] <= 1e-3
                   and res["max_rel_grad_norm_diff"] <= 0.01)
json.dump(res, open(out + ".tmp", "w"), indent=1); print(json.dumps(res, indent=1))
sys.exit(0 if res["pass"] else 1)
EOF
      [[ $? -eq 0 ]] && mv "$OUT/a128.json.tmp" "$OUT/a128.json" ;;
    bm)
      [[ -f $OUT/bm.json ]] && return 0
      rm -rf runs/_smoke/swe_smoke_Bm128
      "$PY" -m tcelm.train.trainer --config configs/train/swe/Bm128.yaml run.name=swe_smoke_Bm128 "${SMK[@]}" \
        train.total_steps=20 train.decay_start=10 train.export_final=true > "$OUT/logs/bm.log" 2>&1 \
        || { tail -30 "$OUT/logs/bm.log"; return 1; }
      "$PY" - runs/_smoke/swe_smoke_Bm128 "$A0" "$OUT/a128.json" "$OUT/bm.json" <<'EOF'
import json, math, sys
from pathlib import Path
run, a0, a128, out = Path(sys.argv[1]), Path(sys.argv[2]), json.load(open(sys.argv[3])), sys.argv[4]
recs = lambda p: {r["step"]: r for r in map(json.loads, open(p / "metrics.jsonl")) if "loss" in r and "event" not in r}
new, old = recs(run), recs(a0)
med = sorted(new[s]["step_time"] for s in range(6, 20))[7]
res = {"steps": len(new), "finite": all(math.isfinite(r["loss"]) and math.isfinite(r["grad_norm"]) for r in new.values()),
       "step1_loss": new[1]["loss"], "a_s0_step1_loss": old[1]["loss"], "step1_loss_diff": new[1]["loss"] - old[1]["loss"],
       "median_step_time_6_19": med, "a128_smoke_median_step_time_6_19": a128["median_step_time_6_19"],
       "step_time_ratio": med / a128["median_step_time_6_19"],
       "lr_steps_1_20": [new[s]["lr"] for s in sorted(new)] == [old[s]["lr"] for s in sorted(new)],
       "exports": sorted(p.name for p in (run / "exports").iterdir())}
res["pass"] = bool(res["steps"] == 20 and res["finite"] and abs(res["step1_loss_diff"]) <= 0.05
                   and abs(res["step_time_ratio"] - 1) <= 0.02 and res["exports"])
json.dump(res, open(out, "w"), indent=1); print(json.dumps(res, indent=1))
sys.exit(0 if res["pass"] else 1)
EOF
      ;;
    export)
      [[ -f $OUT/export.json ]] && return 0
      EXP=$(ls -d runs/_smoke/swe_smoke_Bm128/exports/*_decayed_step* | tail -1)
      [[ -n $EXP ]] || { echo "[bm_smoke] no export" >&2; return 1; }
      "$PY" -m tcelm.eval.run docval --ckpt "$EXP" --sets val_small --max-docs 50 --check-docs 50 --batch-tokens 65536 \
        --out "$OUT/docval50.json" > "$OUT/logs/docval50.log" 2>&1 || { tail -30 "$OUT/logs/docval50.log"; return 1; }
      "$PY" - "$EXP" "$OUT/docval50.json" "$OUT/export.json" <<'EOF'
import hashlib, json, math, sys
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from tcelm.data.loader import ValStream
from tcelm.tokenizer import SweTokenizer, swellm_root
exp, dv, out = Path(sys.argv[1]), json.load(open(sys.argv[2])), sys.argv[3]
root = swellm_root()
want = {}
for line in open(root / "frozen/checksums/ADDENDUM_bm.sha256"):
    h, p = line.split(maxsplit=1)
    p = p.strip()
    if p.startswith("frozen/tokenizers/Bm_128k/"):
        want[Path(p).name] = h
td = exp / "tokenizer_swe"
got = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(td.iterdir()) if f.is_file()}
meta = json.load(open(exp / "tcelm_export.json"))
tok = SweTokenizer(td)  # the embedded directory, not the swe_llm copy
vdir = root / "frozen/eval/Bm_128k"
vs = ValStream(vdir, "val_small")
texts = pq.read_table(vdir / "val_small.texts.parquet", columns=["text"]).column("text").to_pylist()[:50]
ends = np.append(vs.doc_starts[1:], vs.n_tokens)
match = sum(tok.encode(t) + [0] == vs.read(int(vs.doc_starts[d]), int(ends[d] - vs.doc_starts[d])).astype(np.int64).tolist()
            for d, t in enumerate(texts))
def find(o, k):
    if isinstance(o, dict):
        for kk, v in o.items():
            if kk == k: return v
            r = find(v, k)
            if r is not None: return r
    if isinstance(o, list):
        for v in o:
            r = find(v, k)
            if r is not None: return r
tc = find(dv, "tokenizer_check")
res = {"export": str(exp), "files_equal_handoff": got == want and set(want) >= {"tokb_lexicon.pkl"}, "files": sorted(got),
       "export_meta_tokenizer": meta.get("tokenizer"), "export_meta_files_equal": meta.get("tokenizer_files_sha256") == got,
       "embedded_encoder": f"{type(tok.inner).__module__}.{type(tok.inner).__name__}",
       "embedded_encodes_packed": f"{match} / 50", "docval_tokenizer_check": tc,
       "docval_sets": {s: {k: v for k, v in r.items() if k in ("bpb", "loss", "n_docs", "bytes", "tokens")}
                       for s, r in dv.get("sets", {}).items()}}
tc_ok = bool(tc) and all(v == 50 for k, v in tc.items() if k in ("docs", "token_match", "bytes_match"))
bpb_ok = all(math.isfinite(r.get("bpb", float("nan"))) for r in dv.get("sets", {}).values()) and dv.get("sets")
res["pass"] = bool(res["files_equal_handoff"] and res["export_meta_files_equal"] and match == 50 and tc_ok and bpb_ok
                   and res["embedded_encoder"] == "swellm.tokb.bm.TokBm")
json.dump(res, open(out, "w"), indent=1); print(json.dumps(res, indent=1))
sys.exit(0 if res["pass"] else 1)
EOF
      ;;
    scoring)
      [[ -f $OUT/scoring.json ]] && return 0
      EXP=$(ls -d runs/_smoke/swe_smoke_Bm128/exports/*_decayed_step* | tail -1)
      "$PY" -m tcelm.eval.minimal_pairs --model "$EXP" --set swe_blimp --end pair --prefix "Här är en mening." --limit 50 \
        --out "$OUT/mp_gated50.json" > "$OUT/logs/mp_gated50.log" 2>&1 || { tail -30 "$OUT/logs/mp_gated50.log"; return 1; }
      "$PY" -m tcelm.eval.run bench --model "$EXP" --tasks swe_swesat_synonyms --num-fewshot 5 --limit 50 \
        --include-path src/tcelm/eval/swe_bench --batch-size 16 --softmax-dtype float32 \
        --out "$OUT/bench_k5_swesat_synonyms50.json" > "$OUT/logs/bench_k5.log" 2>&1 || { tail -30 "$OUT/logs/bench_k5.log"; return 1; }
      "$PY" - "$EXP" "$OUT" <<'EOF'
import json, math, sys
from pathlib import Path
from tcelm.eval.run import bench_tokenizer_spec
from tcelm.tokenizer import get_tokenizer
import argparse
exp, out = sys.argv[1], Path(sys.argv[2])
spec = bench_tokenizer_spec(argparse.Namespace(model=exp, tokenizer=""))
t = get_tokenizer(spec)
mp = json.load(open(out / "mp_gated50.json"))
bk = json.load(open(out / "bench_k5_swesat_synonyms50.json"))
def nums(o):
    if isinstance(o, dict):
        for v in o.values(): yield from nums(v)
    elif isinstance(o, list):
        for v in o: yield from nums(v)
    elif isinstance(o, (int, float)) and not isinstance(o, bool): yield o
res = {"spec": spec, "encoder": f"{type(t.inner).__module__}.{type(t.inner).__name__}", "kind": t.kind,
       "mp_pairs": mp["pairs"], "mp_all": mp["all"], "bench_tasks": list(bk.get("results", bk).keys())[:5],
       "bench_finite": all(math.isfinite(x) for x in nums(bk.get("results", {})))}
res["pass"] = bool(res["encoder"] == "swellm.tokb.bm.TokBm" and mp["pairs"] == 50 and res["bench_finite"])
json.dump(res, open(out / "scoring.json", "w"), indent=1); print(json.dumps(res, indent=1))
sys.exit(0 if res["pass"] else 1)
EOF
      ;;
    *) echo "unknown part $1" >&2; return 2 ;;
  esac
}
parts=("$@"); [[ ${1:-all} == all ]] && parts=(a128 bm export scoring)
for p in "${parts[@]}"; do
  t0=$SECONDS
  part "$p" || { echo "[bm_smoke] $(date -Is) FAILED $p"; exit 1; }
  echo "[bm_smoke] $(date -Is) passed $p in $(( SECONDS - t0 )) s"
done
