# Systems report: kernels and throughput (P1)

Machine: **DGX Spark**, NVIDIA GB10 (sm_121, compute capability 12.1), 20 Arm cores, 128 GB unified LPDDR5x
(121 GiB visible), driver 580.173.02 / CUDA 13.0. Software: PyTorch 2.14.0+cu130, Triton 3.8.0,
flash-linear-attention 0.6.0, transformers 5.23.0 (`requirements.lock`). The Docker image could not be built
on this host (DECISIONS D-001).

Raw data: `reports/bench_p1_*.json` (throughput sweeps), `reports/bench_p1_profile_final.json` (kernel profile),
`reports/test_results.jsonl` (acceptance tests). Reproduce with `python -m tcelm.train.bench ...`.

## 1. Kernel acceptance tests (T1–T4) on the GB10

| Test | Result | Numbers |
|---|---|---|
| T1 DeltaNet parity, FP32 | **pass** | fla chunk varlen vs naive step-by-step FP32: rel. err out 2.2e-5; dq/dk/dv/dg/dβ ≤ 2.3e-5 (< 1e-4). Triton IEEE fp32 dots; TF32 default would give 1.5e-3 (D-003) |
| T1 DeltaNet parity, BF16 | **pass** | rel. err out 4.1e-3; grads 3.8–5.1e-3 (< 1e-2) |
| T2 state reset | **pass** | packed [A,B] vs [A′,B]: B bitwise identical (FP32 and BF16); vs B alone: max abs diff 0 (BF16), 3.5e-7 (FP32); control without boundary: 0.055 |
| T3 doc mask (layer) | **pass** | varlen FlashAttention / SDPA / flex: B identical to B alone (max abs diff 0); vs SDPA reference ≤ 1.8e-3 rel. (BF16) |
| T3 cross-doc gradient | **pass** | ∂loss_B/∂emb_A **exactly 0** through all attention *and* DeltaNet layers (varlen and SDPA backends) |
| T4 parameter count | **pass** | **476,720,592** = analytic formula = planning figure (emb 50,331,648; attn layer 16,779,776; DeltaNet layer 14,710,928) |

Attention backend decision (spec order): **(1) FlashAttention varlen** via `torch.nn.attention.varlen.varlen_attn`
(FA2 kernels bundled with PyTorch). It passes T3, so the fallbacks are unused. Notes on the fallbacks:
- `flex_attention` passes T3 (forward), but its **backward cannot compile on the GB10**. With head_dim 256 it needs
  114,688 B of shared memory per block; the hardware limit is 101,376 B.
- Per-segment SDPA is the correctness reference. `sdpa_math` is the deterministic variant used by bitwise tests.

Nondeterminism: FlashAttention's backward accumulates `dq` with atomics (~1e-6 relative run to run). All other
kernels (fla GDN, fla conv, fused gated norm, Triton CE, cuBLAS GEMMs) are deterministic in isolation. Effect on
T8: max per-step loss difference 5.3e-4 vs 7.9e-5 with the deterministic attention (D-013).

## 2. Throughput and memory (full 477M model, global batch 256×4096, real document lengths)

Per-micro-step forward+backward timing on cosmopedia token streams (mean visible keys per query under document
masking ≈ 390), plus a measured optimizer step; step time = accum × micro-step + optimizer step.

| Configuration | micro | tokens/s | MFU* | peak mem (GB) | optimizer share |
|---|---|---|---|---|---|
| eager (no compile), FP32 residual, separate projections | 4 | 5,089 | 0.19 | 41.8 | 0.06% |
| + `torch.compile` of norm/SwiGLU/rope pieces | 4 | 7,624 | 0.28 | 32.4 | 0.06% |
| + BF16 residual, fused add+norm, fused projections, BF16 weight cache, Triton CE, FP32 wgrad | 4 | 8,686 | 0.32 | 29.1 | 0.07% |
| + fused SwiGLU backward, separate DeltaNet qkv GEMM (**final**) | **4** | **9,301** | **0.34** | **28.9** | 0.08% |
| final | 8 | 9,042 | 0.33 | 52.1 | 0.05% |

\*MFU = 3.008 GFLOP/token (training FLOPs incl. the tied output head, attention at the measured mean context,
and the DeltaNet chunk recurrence; `tcelm.hooks.flops`) × tokens/s ÷ 82 TFLOPS. The denominator is the
**measured** dense BF16 cuBLAS peak on this GB10 (8192³ GEMM), because NVIDIA publishes no dense-BF16 figure
for GB10. The project's real GEMM shapes reach 60–83 TFLOPS. Against a nominal ~100 TFLOPS the MFU would be
~0.28.

**Choice:** micro-batch 4 (accumulation 64) on the Spark (D-018). The optimizer step (fused AdamW, 0.13–0.14 s)
and cross-entropy (2.8% of GPU time) are both far below the 20% threshold; no further fusion is required.

## 3. Step-time breakdown (torch.profiler, final configuration, micro 8)

Share of CUDA kernel time (3 micro-steps + 1 optimizer step):

| Category | Share | Notes |
|---|---|---|
| GEMMs (cuBLAS: cutlass_80 + nvjet_sm121 kernels) | 43.7% | ~60–83 TFLOPS on the model's shapes |
| fla DeltaNet: chunk GDN fwd/bwd + short conv fwd/bwd + l2norm | 24.7% | conv ≈ 5.8%; GDN kernels tuned for larger-smem GPUs |
| Compiled elementwise (RMSNorm(+add), SwiGLU, RoPE, gates) | 14.7% | memory-bound; at the bandwidth floor |
| Other elementwise (casts, copies, small adds) | 8.5% | |
| Split-gradient concatenation (q/k/v, z/b/a) | 3.4% | was 8.3% before the fused SwiGLU/qkv change |
| Cross-entropy (Triton fused kernel) | 2.8% | logits GEMMs counted under GEMMs |
| Optimizer (fused AdamW, amortized over 3 micro-steps here; 64 in training) | 2.0% | ~0.1% of a real step |

The GB10 is **memory-bandwidth bound** for everything except GEMMs: measured achievable bandwidth is
~165–177 GB/s (nominal 273 GB/s LPDDR5x, shared with the CPU). This is why the fusion and precision work in
DECISIONS D-012 mattered more than GEMM tuning (cuBLAS vs cuBLASLt made no difference).

## 4. Consequences for the compute plan

| Item | Spec assumption | Measured / projected on the Spark |
|---|---|---|
| Sustained throughput | ≈ 15k tok/s | **≈ 9.3k tok/s** micro-benchmark; real data (§5): 9.7k overall, 11.0–11.6k with a quiet desktop |
| 10B-token run | ≈ 7.4 days | **≈ 12.4 days** (+ validation ≈ 4%, checkpoints negligible) |
| LR sweep (3 × 1B) | ≈ 2.5 days | **≈ 3.7 days** |
| Seed-0 run + decay branches (+1.43B) | ≈ 8.5 days | **≈ 14.3 days** |

This is above the **stop threshold** of 8k tok/s (TASK 12.2), so P1 does not stop. The plan nevertheless runs
~1.7× longer than assumed. Recommendation: run the LR sweep and seeds 1–2 in the cloud.

**Cloud, measured (Nebius 1× H100 80GB HBM3, 2026-11-29, DECISIONS D-022):** 102.5k tokens/s, MFU 0.34 against
989 TFLOPS, same code and micro-batch 8 (accum 32), real data; T1–T4 and T7 pass. A 1B-token LR-sweep point
takes ≈ 2.7 h on one H100, a 10B run ≈ 27 h. 8× H100 would be ≈ 3.6 h per 10B run if scaling reaches ~93%
(TASK 7.3); not yet measured. `scripts/cloud_preflight.sh` checks MFU ≥ 0.20, all-reduce bus bandwidth and
checkpoint write time before any run.

## 5. Sustained throughput on real data (P3 smoke run, `reports/smoke.md`)

Production model and batch (256 × 4096), real data stream, 300M tokens, 2026-11-29, desktop session active.
Medians of per-step tokens/s over 20-step windows; GPU telemetry is logged per step in `metrics.jsonl`:

| Steps | Time | Micro × accum | Tokens/s | SM clock (MHz) | GPU temp (°C) | Power (W) | Throttle flags |
|---|---|---|---|---|---|---|---|
| 1–40 | 11:26–12:40 | 8 × 32 | 9.2k | 2,496–2,502 | 71–74 | 66–68 | none |
| 41–120 | 12:42–14:53 | 8 × 32 | 11.1–11.6k | 2,405–2,489 | 68–72 | 62–74 | none |
| 121–200 | 14:58–17:10 | 4 × 64 | 11.0–11.3k | 2,437–2,496 | 68–76 | 61–73 | none |
| 201–240 | 17:16–18:28 | 4 × 64 | 9.1–9.7k | 2,496–2,502 | 76 | 69–71 | none |
| 241–286 | 18:30–20:03 | 4 × 64 | 8.7k | 2,496–2,502 | 74–76 | 67 | none |
| branch 104–125 | 20:13–20:51 | 4 × 64 | 10.2–11.1k | 2,489 | 76–77 | 72–73 | none |

- **Whole run:** 300M tokens in 8.60 h of training wall time = **9.7k tokens/s** including validation (~205 s per
  evaluation of 3 × 2M tokens every 50 steps) and checkpoints (3.6–3.7% overhead); 10.1k tokens/s pure step time.
- **The slow stretches are not the GPU throttling:** clock, temperature, power and throttle flags are the same in
  fast and slow windows. The GB10 also drives the display, and graphics contexts share its SMs: during training
  `nvidia-smi pmon` showed gnome-shell at ~5% and a browser GPU process at ~5% SM time (training process 83%).
  This explains part of the drop (24% at its worst). The rest is unexplained; unified-memory bandwidth taken by
  CPU-side work (the data upload to Nebius ran in the afternoon) is a candidate that was not measured.
- **Real data is faster than the P1 micro-benchmark** (§2, 9.3k at micro 4): 11.0–11.6k in the quiet stretches.
- **Micro 4 vs 8 on real data:** in T8-real (batch 32 × 4096, same data and steps, back-to-back runs) micro 8 ran
  1.2% faster (10,291 vs 10,168 tokens/s, steps 56–100) at 55 vs 33 GB reserved. The smoke run's 11.6k (micro 8)
  vs 11.1–11.3k (micro 4) is in different time windows and confounded by the desktop. Micro 4 stays the Spark
  default (D-018): at most a few percent slower, with 22 GB more headroom under the 75% memory cap (D-024).
- **10B-token run on the Spark:** ≈ 10.4 days at 11.5k tokens/s (quiet desktop, incl. up to ~4% validation and
  checkpoint overhead), ≈ 11.9 days at the smoke run's overall 9.7k, ≈ 13.8 days at 8.7k. Seed 0 with its decay
  branches (+1.43B tokens) adds 14%. Keeping the desktop idle (screen locked, browsers closed) or running headless
  during long runs recovers most of the difference.
