#!/usr/bin/env bash
# T8 on real data with the full 477M model and production kernels (FlashAttention varlen, compile on):
# A: 100 steps uninterrupted (micro 8 / accum 4); B: 50 steps, checkpoint, resume with micro 4 / accum 8,
# 50 steps. Global batch reduced to 32 x 4096 tokens to keep the cost at ~13M tokens per run.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-.venv/bin/python}
OUT=runs/_t8_real; rm -rf "$OUT"
COMMON=(run.out_dir=$OUT data.global_batch_seqs=32 train.total_steps=100 train.warmup_steps=20
        train.val_every=0 train.ckpt_every=50 train.ckpt_milestones=[] train.export_final=false
        train.export_every_tokens=0 train.diag_every=0 train.log_every=10)
$PY -m tcelm.train.trainer --config configs/train/baseline.yaml "${COMMON[@]}" run.name=A data.micro_batch_seqs=8
$PY -m tcelm.train.trainer --config configs/train/baseline.yaml "${COMMON[@]}" run.name=B data.micro_batch_seqs=8 \
    train.stop_after_steps=50
$PY -m tcelm.train.trainer --config configs/train/baseline.yaml "${COMMON[@]}" run.name=B data.micro_batch_seqs=4 \
    run.resume=$OUT/B/checkpoints/step_000050
$PY - <<'PYEOF'
import json
L = lambda n: {json.loads(l)["step"]: json.loads(l) for l in open(f"runs/_t8_real/{n}/metrics.jsonl")}
a, b = L("A"), L("B")
d = {s: abs(a[s]["loss"] - b[s]["loss"]) for s in a}
res = {"test": "T8-real", "model": "477M full", "data": "real (data/train)", "global_batch": "32x4096",
       "split": "A micro8/accum4; B micro8 -> resume micro4/accum8 at step 50", "attn": "varlen (FA, nondeterministic dq)",
       "max_diff_steps_1_50": max(d[s] for s in range(1, 51)), "max_diff_steps_51_100": max(d[s] for s in range(51, 101)),
       "loss_step1": a[1]["loss"], "loss_step100": a[100]["loss"], "pass_1e-3": max(d.values()) < 1e-3}
print(json.dumps(res, indent=1))
open("reports/test_results.jsonl", "a").write(json.dumps(res) + "\n")
PYEOF
