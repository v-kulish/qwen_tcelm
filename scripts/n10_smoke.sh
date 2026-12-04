#!/usr/bin/env bash
# N10 code-path test (small document counts, analysis_cache/n10_smoke): every stage on one pure-attention model,
# one hybrid and one of ours, plus the HF-path vs our-code check. Run through the Spark queue (GPU).
set -euo pipefail
cd "$(dirname "$0")/.."
export N10_SMOKE=1
for m in smollm2_135m qwen35_0.8b ours_10B_d; do
  for st in tokens states "n7 probe_ood" x5 n8 x4; do
    echo "== $m $st"; .venv/bin/python -m tcelm.analysis.cross_model ${st%% *} $m ${st#* } 2>&1 | grep -v "Warning\|falling back" | tail -3
  done
done
echo "== check"; .venv/bin/python -m tcelm.analysis.cross_model check ours_10B_d 2>&1 | tail -2
