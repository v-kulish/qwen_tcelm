# Note for the planning agent: B and B64 throughput on the H100 (2026-12-07, 21:00)

**Measured:** in the Stage-1 queue, before B s0 started.
- Configs: `configs/train/swe/tput_{b128,b64}_0p5b.yaml`.
- 50 steps, full batch 2^20 tokens, compiled.
- Median over steps 5–50, the same rule as A's run.
**Records:** `reports/swe/tput/*.metrics.jsonl`; `reports/swe/stage_plan_costed.md` §1 is updated.

| Arm | Model | tokens/s | s/step | MFU | MB/s of text | GPU memory | Screen (steps to `screen_25`) | Screen GPU-h |
|---|---|---|---|---|---|---|---|---|
| A | 0.5B @ 128k | 91,150 | 11.50 | 0.348 | 0.417 | 59 GB | 2,364 | 7.6 |
| **B** | 0.5B @ 128k | **90,702** | **11.56** | 0.346 | 0.373 | 59 GB | 2,624 | **8.4** |
| **B64** | 0.5B @ 64k | **98,445** | **10.65** | 0.337 | 0.390 | 55 GB | 2,724 | **8.1** |

**Bytes per token:** from each stream's own `doc_meta`, over its screen region. A_128k 4.570, B_128k 4.117,
B_64k 3.966.

**Reading:**
- **B runs at A's speed per token** (−0.5%: the same model, so the same FLOPs per token).
  - It needs 11% more tokens for the same bytes, so its text throughput is 0.373 against A's 0.417 MB/s.
  - At data parity this is the extra compute that the equal-compute control (`swe_A128_s0_ec`) accounts for.
- **B64 is 8% faster per token** (smaller LM head) and needs 15% more tokens than A for the same bytes.
  - Its screen costs 8.1 GPU-h, against A's 7.6.
  - Its step count differs from A's by 15% (> 5%), so under the planner's §5 rule a Stage-2 B64 screen gets its own
    equal-compute control. The cheapest route continues the B control's trunk (`swe_A128_s0_ec`, step 2,099) at
    constant LR to step 2,179 (0.8 × 2,724), then decays to step 2,724: 625 steps, ≈ 2.0 GPU-h.
- **Stage 1 is unchanged:** about 35 GPU-h with the control, ending ≈ 2026-12-09 00:30.
