#!/usr/bin/env bash
# Run on a newly rented machine BEFORE launching training. Fails loudly (exit 1) if the machine is
# slower than expected. Thresholds derive from P1 on the DGX Spark (reports/systems.md).
#   scripts/cloud_preflight.sh [--no-data]       # report -> runs/_preflight/<host>_<time>/
# Env overrides: MIN_BUSBW_GBPS (default 8), MIN_MFU (default 0.20), MIN_SCALING (default 0.80),
#               PREFLIGHT_STEPS (default 50), WARMUP_STEPS_SKIPPED (default 10)
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-$([[ -x .venv/bin/python && -z "${IN_CONTAINER:-}" ]] && echo .venv/bin/python || echo python)}
OUT=runs/_preflight/$(hostname)_$(date +%Y%m%d_%H%M%S); mkdir -p "$OUT"
NGPU=$(nvidia-smi -L | wc -l)
MIN_BUSBW=${MIN_BUSBW_GBPS:-8}; MIN_MFU=${MIN_MFU:-0.20}; MIN_SCALING=${MIN_SCALING:-0.80}
FAIL=0; fail(){ echo "PREFLIGHT FAIL: $*" | tee -a "$OUT/summary.txt"; FAIL=1; }
log(){ echo "$*" | tee -a "$OUT/summary.txt"; }

log "== host $(hostname), $NGPU GPU(s), $(nproc) CPU cores ($(( $(nproc) / NGPU )) per GPU)"
nvidia-smi -L | tee "$OUT/gpus.txt"
nvidia-smi topo -m > "$OUT/topo.txt" 2>&1; cat "$OUT/topo.txt"
nvidia-smi -q > "$OUT/nvidia-smi-q.txt"
nvidia-smi --query-gpu=index,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max \
  --format=csv | tee "$OUT/pcie.txt"
if awk -F', ' 'NR>1 && $4 != $5 {bad=1} END{exit !bad}' "$OUT/pcie.txt"; then fail "PCIe link width below max on some GPU"; fi
[[ $(( $(nproc) / NGPU )) -ge 4 ]] || fail "fewer than 4 CPU cores per GPU"

log "== disk throughput (data/ volume)"
mkdir -p data
if command -v fio >/dev/null; then
  fio --name=seqread --filename=data/.fio_test --size=4G --rw=read --bs=4M --direct=1 --numjobs=1 \
      --output-format=terse --minimal --create_on_open=1 2>/dev/null | awk -F';' '{print "read KB/s:", $7}' | tee -a "$OUT/summary.txt"
  rm -f data/.fio_test
else
  dd if=/dev/zero of=data/.dd_test bs=4M count=1024 oflag=direct 2>&1 | tail -1 | tee -a "$OUT/summary.txt"
  dd if=data/.dd_test of=/dev/null bs=4M iflag=direct 2>&1 | tail -1 | tee -a "$OUT/summary.txt"; rm -f data/.dd_test
fi

# A full checkpoint (model 1.8 GiB + AdamW moments 3.6 GiB = 5.4 GiB) must be written within the preemption
# notice: spot VMs get SIGTERM 60 s before the stop and systemd allows the job 55 s (TimeoutStopSec). On a
# shared filesystem the write speed can depend on its size (Nebius: performance grows with each 4 TiB; the docs
# do not say what a smaller one gets), so measure it where checkpoints go.
MAX_CKPT_S=${MAX_CKPT_WRITE_S:-40}
mkdir -p runs
T0=$(date +%s.%N)
dd if=/dev/zero of=runs/.ckpt_write_test bs=64M count=87 conv=fsync status=none
T1=$(date +%s.%N); rm -f runs/.ckpt_write_test
CK_S=$(awk -v a="$T0" -v b="$T1" 'BEGIN{printf "%.1f", b-a}')
log "checkpoint-size write (5.4 GiB, fsync) to runs/: ${CK_S} s ($(awk -v s="$CK_S" 'BEGIN{printf "%.0f", 5568/s}') MiB/s; max ${MAX_CKPT_S} s)"
awk -v s="$CK_S" -v m="$MAX_CKPT_S" 'BEGIN{exit !(s>m)}' && \
  fail "a checkpoint takes ${CK_S} s to write (> ${MAX_CKPT_S} s): a preemption would lose up to train.ckpt_every_minutes of work; grow the shared filesystem (it can only be increased) and re-run"

if [[ $NGPU -gt 1 ]]; then
  log "== all-reduce bandwidth"
  if command -v all_reduce_perf >/dev/null; then
    all_reduce_perf -b 64M -e 1G -f 2 -g "$NGPU" | tee "$OUT/nccl_tests.txt"
    BUS=$(awk '/^ +1073741824/ {print $(NF-1)}' "$OUT/nccl_tests.txt" | tail -1)
  else
    $PY -m torch.distributed.run --standalone --nproc_per_node="$NGPU" -m tcelm.train.allreduce_bench --mb 1024 \
      | tee "$OUT/allreduce.txt"
    BUS=$(grep -o 'busbw=[0-9.]*' "$OUT/allreduce.txt" | cut -d= -f2)
  fi
  log "all-reduce busbw @1GB: ${BUS:-?} GB/s (min $MIN_BUSBW)"
  awk -v b="${BUS:-0}" -v m="$MIN_BUSBW" 'BEGIN{exit !(b<m)}' && fail "all-reduce bus bandwidth ${BUS} < ${MIN_BUSBW} GB/s"
fi

log "== acceptance tests T1-T4 (+T7 export parity)"
# FP32 test cases: tf32x3 (3 TF32 tensor-core MMAs, ~FP32 accuracy). IEEE fp32 dots (the tests' default) make
# ptxas run > 19 min on one fla autotune config for sm_90a (H100); measured: T1 FP32 rel err 2.3e-5 either way.
# Applies to the tests only; the throughput run below uses the production settings.
TRITON_F32_DEFAULT=${PREFLIGHT_F32_DEFAULT:-tf32x3} \
$PY -m pytest tests/test_t1_t2_deltanet.py tests/test_t3_t4_attention_params.py tests/test_t7_hf_export.py -q \
  -p no:cacheprovider 2>&1 | tail -5 | tee -a "$OUT/summary.txt"
[[ ${PIPESTATUS[0]} -eq 0 ]] || fail "acceptance tests failed"

log "== ${PREFLIGHT_STEPS:-50}-step throughput test (production config, $([[ -f data/manifest.json && "${1:-}" != --no-data ]] && echo real || echo synthetic) data)"
DATA_ARGS=(); [[ -f data/manifest.json && "${1:-}" != "--no-data" ]] || DATA_ARGS=(data.synthetic=true)
NGPU=$NGPU scripts/launch.sh configs/train/baseline.yaml run.name=preflight_$(hostname) run.out_dir="$OUT" \
  train.stop_after_steps=${PREFLIGHT_STEPS:-50} train.val_every=0 train.ckpt_every=0 train.ckpt_milestones=[] \
  train.export_final=false train.export_every_tokens=0 train.diag_every=0 train.log_every=10 "${DATA_ARGS[@]}" \
  > "$OUT/throughput.log" 2>&1 || fail "throughput run crashed (see $OUT/throughput.log)"
$PY - "$OUT" "$NGPU" "$MIN_MFU" "$MIN_SCALING" "${WARMUP_STEPS_SKIPPED:-10}" <<'PYEOF' | tee -a "$OUT/summary.txt"
import json, sys, glob, statistics
out, ngpu, min_mfu, min_scal, skip = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])
m = [json.loads(l) for f in glob.glob(f"{out}/preflight_*/metrics.jsonl") for l in open(f)]
m = [r for r in m if r["step"] > skip]        # skip compile / autotune warmup
tps = statistics.median(r["tokens_per_s"] for r in m); mfu = statistics.median(r["mfu"] for r in m)
# single-GPU reference: MFU measured on the Spark (P1) is the per-GPU efficiency target
SPARK_MFU = 0.32
scal = mfu / SPARK_MFU
print(f"tokens/s={tps:,.0f} ({tps/ngpu:,.0f}/GPU) MFU={mfu:.3f} est. scaling vs Spark per-GPU efficiency={scal:.2f}")
print(f"10B-token run ETA: {1e10/tps/3600:.1f} h")
bad = []
if mfu < min_mfu: bad.append(f"MFU {mfu:.3f} < {min_mfu}")
if ngpu > 1 and scal < min_scal: bad.append(f"scaling {scal:.2f} < {min_scal}")
print("THROUGHPUT FAIL: " + "; ".join(bad) if bad else "throughput OK")
sys.exit(1 if bad else 0)
PYEOF
[[ ${PIPESTATUS[0]} -eq 0 ]] || FAIL=1
[[ $FAIL -eq 0 ]] && log "PREFLIGHT PASSED" || { log "PREFLIGHT FAILED - do not launch training; report to owner"; exit 1; }
