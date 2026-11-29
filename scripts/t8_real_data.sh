#!/usr/bin/env bash
# T8 on real data with the full 477M model and production kernels (FlashAttention varlen, compile on).
# Global batch reduced to 32 x 4096 tokens to keep the cost low.
#
#   A  100 steps uninterrupted (micro 8 / accum 4), checkpoint at step 50
#   C  resume A's step-50 checkpoint with the SAME split (micro 8 / accum 4)   -> noise floor
#   B  resume A's step-50 checkpoint with a DIFFERENT split (micro 4 / accum 8) -> resume + re-split
#
# Why branch both from A (first version of this test, 2026-11-29, ran A and B as two separate runs): FlashAttention's
# backward is nondeterministic (dq atomics). At lr 2e-3 with this small batch, two identically configured runs
# already differed by up to 0.98 in per-step loss BEFORE the resume (a loss spike in one of them), so that design
# could not tell resume error from run-to-run noise. Branching B and C from one checkpoint isolates the resume:
# steps 51-55 must agree within 1e-3 (state, data position, LR schedule, optimizer moments), and the later
# divergence of B must be of the same size as the same-split control C.
#
# KEEP_A=1 reuses an existing runs/_t8_real/A (its metrics and step-50 checkpoint).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-.venv/bin/python}
OUT=runs/_t8_real
COMMON=(run.out_dir=$OUT data.global_batch_seqs=32 train.total_steps=100 train.warmup_steps=20
        train.val_every=0 train.ckpt_every=50 train.ckpt_milestones=[] train.export_final=false
        train.export_every_tokens=0 train.diag_every=0 train.log_every=10)
if [[ ${KEEP_A:-0} == 1 && -f $OUT/A/checkpoints/step_000050/COMPLETE && -f $OUT/A/metrics.jsonl ]]; then
  echo "reusing $OUT/A"
  rm -rf "${OUT:?}/B" "${OUT:?}/C"
else
  rm -rf "${OUT:?}"
  $PY -m tcelm.train.trainer --config configs/train/baseline.yaml "${COMMON[@]}" run.name=A data.micro_batch_seqs=8
fi
CK=$OUT/A/checkpoints/step_000050
$PY -m tcelm.train.trainer --config configs/train/baseline.yaml "${COMMON[@]}" run.name=C data.micro_batch_seqs=8 \
    run.resume=$CK
$PY -m tcelm.train.trainer --config configs/train/baseline.yaml "${COMMON[@]}" run.name=B data.micro_batch_seqs=4 \
    run.resume=$CK
$PY - <<'PYEOF'
import json, time
L = lambda n: {json.loads(l)["step"]: json.loads(l) for l in open(f"runs/_t8_real/{n}/metrics.jsonl")}
a, b, c = L("A"), L("B"), L("C")
steps = range(51, 101)
dB = {s: abs(a[s]["loss"] - b[s]["loss"]) for s in steps}
dC = {s: abs(a[s]["loss"] - c[s]["loss"]) for s in steps}
early = range(51, 56)
res = {"test": "T8-real", "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "model": "477M full", "data": "real (data/train)",
       "global_batch": "32x4096", "attn": "varlen (FA, nondeterministic dq)",
       "design": "A 0-100 micro8; B and C resume A@50: C micro8 (noise floor), B micro4/accum8",
       "B_step51": dB[51], "C_step51": dC[51],
       "B_max_51_55": max(dB[s] for s in early), "C_max_51_55": max(dC[s] for s in early),
       "B_max_51_100": max(dB.values()), "C_max_51_100": max(dC.values()),
       "B_mean_51_100": sum(dB.values()) / 50, "C_mean_51_100": sum(dC.values()) / 50,
       "loss_step100": {"A": a[100]["loss"], "B": b[100]["loss"], "C": c[100]["loss"]},
       "pass_resume_1e-3_steps_51_55": max(dB[s] for s in early) < 1e-3 and max(dC[s] for s in early) < 1e-3,
       "pass_strict_1e-3_all_steps": max(dB.values()) < 1e-3}
print(json.dumps(res, indent=1))
open("reports/test_results.jsonl", "a").write(json.dumps(res) + "\n")
PYEOF
