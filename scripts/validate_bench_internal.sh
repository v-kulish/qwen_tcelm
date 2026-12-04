#!/usr/bin/env bash
# D-058 validation: the internal benchmark path (our model code inside lm-eval's HFLM) must reproduce the HF path on a
# baseline export (seed 0, d2.5B), first 200 items per task; plus the A-1 register's GPU test. Spark queue job.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
EXP=$(ls -d runs/baseline_s0_d2p5B/exports/*_decayed_step* | tail -1)
OUT=analysis_cache/bench_validation; mkdir -p "$OUT"
[[ -f $OUT/hf.json ]] || $PY -m tcelm.eval.run bench --model "$EXP" --batch-size 16 --limit 200 --out "$OUT/hf.json"
[[ -f $OUT/internal.json ]] || $PY -m tcelm.eval.run bench-internal --model "$EXP" --config reports/baseline_s0/branch_d2p5B/config.resolved.yaml --batch-size 16 --limit 200 --out "$OUT/internal.json"
$PY - "$OUT" <<'PYEOF'
import json, sys
o = sys.argv[1]
a, b = json.load(open(f"{o}/hf.json"))["tasks"], json.load(open(f"{o}/internal.json"))["tasks"]
worst = 0.0
for t in sorted(a):
    d = b[t]["value"] - a[t]["value"]; worst = max(worst, abs(d))
    print(f"{t:16s} hf {a[t]['value']:.4f} internal {b[t]['value']:.4f} diff {d:+.4f}")
print("max |diff|", round(worst, 4), "PASS" if worst <= 0.015 else "FAIL (> 3 items of 200)")
sys.exit(0 if worst <= 0.015 else 1)
PYEOF
$PY -m pytest tests/test_context_register.py -q
