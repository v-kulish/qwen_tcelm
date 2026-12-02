#!/usr/bin/env bash
# E1 geometry audit driver (TASK_P6_E1 §8.2), resumable: every stage skips if its output exists.
#   scripts/e1_run.sh seed0     seed-0 models: s0_10B_d, s0_2.5B_d, s0_init first, then the other checkpoints;
#                               checkpoint-chain and decay-effect comparisons; probes for the seed-0 probe models
#   scripts/e1_run.sh seeds25   cross-seed at 2.5B with the seeds available on the Spark: core/post/fmt, all pairs
#                               (10 with 5 seeds), layer heatmap s0 vs s1, probes for s1_2.5B_d; rerun as seeds arrive
#   scripts/e1_run.sh seeds5    cross-seed at 5B (s1, s2 as available): core/post/fmt + pairs (3 with 3 seeds)
# Log: runs/_e1_<phase>.log (when started with setsid nohup ... > runs/_e1_<phase>.log 2>&1 &)
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-.venv/bin/python}
FAILED=0
st() {
  echo "[$(date '+%F %T')] $*"
  scripts/memguard.sh "$PY" -m tcelm.analysis.run_stage "$@" 2>&1 | grep -v -iE "warning|warn\(" | tail -3
  local rc=${PIPESTATUS[0]}
  [[ $rc -eq 0 ]] || { FAILED=$((FAILED + 1)); echo "[$(date '+%F %T')] FAILED $* (exit $rc)"; }
}
model() { st core "$1"; st post "$1"; st fmt "$1"; }
case ${1:?phase} in
  seed0)
    for m in s0_10B_d s0_2.5B_d s0_init; do model $m; done
    for m in s0_10B_d s0_2.5B_d; do st controls $m; done
    for m in s0_5B_d s0_1.0B_s s0_2.0B_s s0_3.0B_s s0_4.0B_s s0_5.0B_s s0_6.0B_s s0_7.0B_s s0_8.0B_s s0_9.0B_m; do
      model $m
    done
    st controls s0_5B_d
    chain=(s0_init s0_1.0B_s s0_2.0B_s s0_3.0B_s s0_4.0B_s s0_5.0B_s s0_6.0B_s s0_7.0B_s s0_8.0B_s s0_9.0B_m s0_10B_d)
    for i in $(seq 0 $(( ${#chain[@]} - 2 ))); do st pair "${chain[$i]}" "${chain[$((i + 1))]}"; done
    for m in "${chain[@]:0:${#chain[@]}-2}"; do st pair "$m" s0_10B_d; done
    st pair s0_2.0B_s s0_2.5B_d; st pair s0_4.0B_s s0_5B_d; st pair s0_8.0B_s s0_10B_d   # decay effect
    st pair s0_2.5B_d s0_5B_d; st pair s0_5B_d s0_10B_d; st pair s0_4.0B_s s0_8.0B_s   # G1 (b) alternative
    for m in s0_2.5B_d s0_10B_d s0_init s0_5B_d; do st probes $m; done
    for m in s0_2.5B_d s0_10B_d; do st probes_f2 $m; done   # F2 context-gain fix (D-036)
    ;;
  seeds25|seeds5)
    # only seeds whose decayed export is on the Spark (scripts/p6_fetch.sh); rerun later to add the others
    size=${1#seeds}; [[ $size == 25 ]] && tag=2.5B dir=d2p5B || tag=5B dir=d5B
    S=(s0_${tag}_d)
    for k in 1 2 3 4; do
      compgen -G "runs/baseline_s${k}_${dir}/exports/*_decayed_step*/model.safetensors" >/dev/null && S+=(s${k}_${tag}_d)
    done
    echo "[$(date '+%F %T')] $1: models ${S[*]}"
    for m in "${S[@]:1}"; do model $m; done
    for i in $(seq 0 $(( ${#S[@]} - 1 ))); do for j in $(seq $((i + 1)) $(( ${#S[@]} - 1 ))); do
      st pair "${S[$i]}" "${S[$j]}"; done; done
    if [[ $1 == seeds25 && " ${S[*]} " == *" s1_2.5B_d "* ]]; then st heatmap s0_2.5B_d s1_2.5B_d; st probes s1_2.5B_d; fi
    ;;
  *) echo "unknown phase $1"; exit 1 ;;
esac
echo "[$(date '+%F %T')] phase $1 finished ($FAILED failed)"
exit $(( FAILED > 0 ))
