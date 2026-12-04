#!/usr/bin/env bash
# N10 code-path test of the split stages (states fit / per set, resumable X5 under a tiny budget, N8 per set) on
# ours_2.5B_d in analysis_cache/n10_smoke. Run through the Spark queue (GPU).
set -euo pipefail
cd "$(dirname "$0")/.."
export N10_SMOKE=1
m=ours_2.5B_d
run() { echo "== $*"; .venv/bin/python -m tcelm.analysis.cross_model "$@" 2>&1 | grep -v "Warning\|falling back\|Loading weights" | tail -2; }
run tokens $m
run states $m fit; run states $m probe_id; run states $m probe_ood; run states $m probe_id
run n7 $m probe_ood
for i in 1 2 3 4 5 6 7 8; do N10_BUDGET_MIN=0.02 run x5 $m; [[ -f analysis_cache/n10_smoke/$m/x5.json ]] && break; done
ls analysis_cache/n10_smoke/$m/x5_parts | wc -l; test -f analysis_cache/n10_smoke/$m/x5.json
run n8 $m probe_id; run n8 $m probe_ood
run check $m
