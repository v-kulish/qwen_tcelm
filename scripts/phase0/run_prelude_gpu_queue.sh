#!/usr/bin/env bash
# Sequential, idempotent GPU runner for Prelude 9B Phase 0 (P0.1 -> P0.2 -> P0.3 -> P0.4 -> P0.7)
# Strictly obeys DGX Spark rules: ONE GPU job at a time inside choom + memguard.sh.
set -euo pipefail

ROOT="/home/dianegative/qwen_tcelm"
PY="$ROOT/.venv/bin/python"
LOGDIR="$ROOT/reports/phase0/logs"
mkdir -p "$LOGDIR"

run_stage() {
    local name="$1"
    shift
    local done_flag="$LOGDIR/${name}.DONE"
    local log_file="$LOGDIR/${name}.log"
    if [[ -f "$done_flag" ]]; then
        echo "[$(date -Is)] SKIP $name (already done: $done_flag)"
        return 0
    fi
    echo "[$(date -Is)] START $name -> $log_file"
    "$@" 2>&1 | tee "$log_file"
    local rc=${PIPESTATUS[0]}
    if [[ $rc -ne 0 ]]; then
        echo "[$(date -Is)] FAIL $name (rc=$rc)"
        exit $rc
    fi
    date -Is > "$done_flag"
    echo "[$(date -Is)] DONE $name"
}

echo "[$(date -Is)] === Phase 0 Prelude 9B GPU Queue Starting ==="

run_stage "p01_post_anneal" \
    "$PY" -u "$ROOT/scripts/phase0/p01_block_sink_skip.py" \
    --rev post-anneal --n-per-set 24 --max-len 1024 --n-dev-means 16 --batch-tokens 8192

run_stage "p02_post_anneal" \
    "$PY" -u "$ROOT/scripts/phase0/p02_sliding_window.py" \
    --rev post-anneal --n-per-set 12 --max-len 4096 --batch-tokens 8192

run_stage "p03_checkpoint_splice" \
    "$PY" -u "$ROOT/scripts/phase0/p03_checkpoint_splice.py" \
    --n-dev-per-set 16 --n-test-per-set 24 --max-len 512 --batch-tokens 4096

run_stage "p04_held_middle" \
    "$PY" -u "$ROOT/scripts/phase0/p04_held_middle.py" \
    --rev post-anneal --n-per-set 24 --max-len 1024 --batch-tokens 8192

run_stage "p07_latent_zoo" \
    "$PY" -u "$ROOT/scripts/phase0/p07_latent_zoo.py" \
    --rev post-anneal --d-c 1024 --K 4 --n-dev-per-set 24 --n-test-per-set 20 --max-len 1024 --steps 1000 --batch-tokens 4096

echo "[$(date -Is)] === Phase 0 Prelude 9B GPU Queue COMPLETE ==="
