# E0: baseline and noise floor (first pass, 2026-12-03)

> **Status: first pass (after the 2.5B results of seeds 0–2).**
> - The H100 queue order changed (D-038): seeds 1–2 go to 5B before seeds 3–4 run at 2.5B.
> - So this pass has **n = 3 at 2.5B** and **n = 1 at 5B**. Seed 1's 5B branch finishes on Thu Dec 3 (~04:00) and
>   seed 2's later that day.
> - The second pass follows the 5B milestone. A final update follows seeds 3–4 if they run.
> - All numbers are H100 evaluations. Generated tables: `reports/E0_tables.md` and `reports/E0_stats.json`
>   (`scripts/e0_report.py`).

## 1. Recipe and runs

**Recipe:** frozen as in base TASK §5.
- 476.7M-parameter hybrid model: 28 layers, GatedDeltaNet with attention every 4th layer.
- Global batch 256 × 4,096 tokens, AdamW (0.9, 0.95), weight decay 0.1, clip 1.0, z-loss 1e-4.
- WSD schedule: 500 warmup steps, peak LR 4e-3, 1−√ decay over the final 20%.

**Seeds** differ in the init seed only. The data order is the same for every seed (base TASK §5.1).

**Decayed models (d-branches):**
- 2.5B: trunk to step 1,907, then a 477-step decay
- 5B: trunk to step 3,815, then a 954-step decay
- 10B: the full run (seed 0)

| Seed | 2.5B | 5B | 10B |
|---|---|---|---|
| 0 | done | done | done |
| 1 | done | branch running (Thu ~04:00) | — |
| 2 | done | queued (Thu ~13:00) | — |
| 3 | queued (Thu ~19:00) | — | — |
| 4 | queued (Fri ~03:00) | — | — |

**Exactness checks (P6, `reports/p6/checks_s*.json`):**
- the step-0 batch hash
- LR at the checked steps equal to the 10B recipe
- the init fingerprint against the x86 precomputation (D-035)
- trunk resume: LR, data position and optimizer fingerprint
- branch resume: the stop probe (the step N+1 loss computed without an update) equals the branch's first step and
  the trunk's resumed step, **bit for bit**. This held for s1 at steps 1,908 and 3,816 and for s2 at step 1,908.

## 2. Main table (per-document protocol)

| Seed | Model | val_fwe | val_fwe_clean | val_cosmo | val_web_raw | Benchmark mean |
|---|---|---|---|---|---|---|
| 0 | 2.5B | 0.8684 | 0.8775 | 0.5135 | 0.9188 | 0.456 |
| 1 | 2.5B | 0.8676 | 0.8767 | 0.5136 | 0.9177 | 0.464 |
| 2 | 2.5B | 0.8685 | 0.8776 | 0.5145 | 0.9189 | 0.464 |
| 0 | 5B | 0.8298 | 0.8407 | 0.4692 | 0.8820 | 0.484 |
| 0 | 10B | 0.8006 | 0.8129 | 0.4348 | 0.8542 | 0.506 |

- The validation columns are bits per byte. Nats and all 8 benchmarks (HellaSwag, ARC-E, ARC-C, PIQA, WinoGrande,
  OBQA, LAMBADA, SciQ) are in `E0_tables.md`.
- `val_fwe_clean` is `val_fwe` minus the 1,384 documents with more than 50% 13-gram overlap with training data
  (23,148 documents, 23.6M tokens).
- **Cross-platform check:** H100 vs Spark per-document bpb differs by ≤ 4.9e-6 and benchmarks by ≤ 0.0047 (near-tie
  flips). Reported numbers are H100.

## 3. Noise floor

At 2.5B, n = 3. The SD is the sample SD (ddof 1); its 95% CI comes from the chi-square distribution.

| Metric | Mean | SD [95% CI] | Range |
|---|---|---|---|
| val_fwe bpb | 0.8682 | 0.0005 [0.0003, 0.0033] | 0.8676–0.8685 |
| val_fwe_clean bpb | 0.8773 | 0.0005 [0.0003, 0.0031] | 0.8767–0.8776 |
| val_cosmo bpb | 0.5139 | 0.0006 [0.0003, 0.0035] | 0.5135–0.5145 |
| val_web_raw bpb | 0.9184 | 0.0007 [0.0004, 0.0043] | 0.9177–0.9189 |
| benchmark mean | 0.4613 | 0.0045 [0.0023, 0.0284] | 0.4560–0.4639 |

- With 3 seeds the CI of the SD is wide: the upper end is ~6× the point estimate. Seeds 3–4 would narrow it to ~2.1×.
- At 5B, only seed 0 is in so far. **At 10B only seed 0 exists**, and the 5B spread will be the working estimate for
  10B.

**Seed spread relative to model differences:**
- The per-document bpb SD is 0.06–0.08% of the value.
- The 2.5B → 5B gain of seed 0 is 0.037 bpb on `val_fwe_clean`, about 75 SDs.
- The decay alone is worth ≈ 0.17 nats (packed `val_fwe_small`) at 10B.

## 4. Precision of each metric

| Benchmark | Seed SD | Mean stderr | SD / stderr |
|---|---|---|---|
| HellaSwag | 0.0008 | 0.0048 | 0.16 |
| WinoGrande | 0.0016 | 0.0141 | 0.12 |
| LAMBADA | 0.0056 | 0.0064 | 0.87 |
| ARC-E | 0.0064 | 0.0103 | 0.62 |
| OBQA | 0.0140 | 0.0209 | 0.67 |
| PIQA | 0.0099 | 0.0110 | 0.90 |
| ARC-C | 0.0168 | 0.0130 | 1.29 |
| SciQ | 0.0193 | 0.0139 | 1.39 |

- A benchmark resolves a difference of 2 × the seed SD between two single runs only if 2·SD > 1.96·√2·stderr, that
  is SD/stderr > 1.39. Only SciQ meets this, and only barely.
- For HellaSwag and WinoGrande the item-sampling error is 6–8× the seed spread. They cannot see seed-level
  differences at all.
- **Consequence for E2:** the primary metrics are per-document bpb (`val_fwe_clean`, `val_web_raw`). Their seed SD is
  ~0.0005–0.0007, and their sampling error is negligible (23.6M tokens).
- Benchmarks enter only as a no-regression check against their own stderr (`docs/prereg/E2_screen.md` §5, rule 4).

## 5. LR sweep vs noise

- The sweep found 8e-3 better than 4e-3 by 0.004 in final packed `val_fwe_small` loss, at 1B tokens.
- The seed SD of the same metric at 2.5B is 0.0015 (n = 3, 95% CI 0.0008–0.0094). So the gap is ~2.7 seed SDs:
  outside the point estimate of the seed spread, but within the CI's upper end.
- **Caveat:** the sweep ran at 1B tokens, without a decay, on single seeds. The 2.5B spread is measured after a decay.
- The decision to keep 4e-3 (D-026) stands. The gap is not large enough to call 8e-3 better with
  confidence, and 4e-3 was the stability choice.

## 6. Curves, frequency, calibration, long context

**Validation curves** (packed `val_fwe_small`, loss in nats):

| Step | 500 | 1,000 | 1,500 | 1,750 | 1,907 (trunk) | 2,384 (d2.5B) |
|---|---|---|---|---|---|---|
| seed 0 | 3.484 | 3.121 | 3.001 | 2.967 | — | 2.7921 |
| seed 1 | 3.466 | 3.118 | 2.998 | 2.965 | 2.943 | 2.7897 |
| seed 2 | 3.465 | 3.122 | 3.000 | 2.968 | 2.944 | 2.7925 |

- Seed 0's 10B curve: 3.121 (1k) → 2.818 (4k) → 2.752 (7k) → 2.579 (9,537). The decay is worth ≈ 0.17.
- The seeds differ by ≤ 0.02 at step 500 and by ≤ 0.004 from step 1,000 on.

**Packed protocol** (`E0_tables.md`, "Packed protocol"):

| Seed / model | val_fwe packed bpb | ECE | Loss, rarest decile | Loss, most frequent decile | val_long, pos 0–64 | val_long, pos 4,032–4,096 |
|---|---|---|---|---|---|---|
| s0 2.5B | 0.8759 | 0.0086 | 4.590 | 1.138 | 4.147 | 3.276 |
| s1 2.5B | 0.8751 | 0.0084 | 4.584 | 1.138 | 4.149 | 3.283 |
| s2 2.5B | 0.8760 | 0.0087 | 4.588 | 1.139 | 4.148 | 3.271 |
| s0 5B | 0.8374 | 0.0076 | 4.343 | 1.104 | 4.033 | 3.129 |
| s0 10B | 0.8082 | 0.0066 | 4.169 | 1.071 | 3.955 | 3.028 |

- **Calibration** is good and improves with scale: ECE 0.009 → 0.007.
- **Token frequency:** more training helps rare tokens most. From 2.5B to 10B the rarest decile improves by 0.42 nats
  and the most frequent by 0.07.
- **Long context:** `val_long` (4k-token book windows) improves monotonically with position at every scale. Late
  positions gain as much from scale as early ones (−0.25 vs −0.19 nats, 2.5B → 10B).

## 7. Stability

| Run | Max grad norm after warmup (step) | After step 1,000 | Loss spikes > 0.3 |
|---|---|---|---|
| s0 10B run | 2.00 (592, clipped; recovered in 8 steps) | 0.27 | 0 |
| s1 trunk to 1,907 | 0.27 (528) | 0.17 | 0 |
| s2 trunk to 1,907 | 0.39 (536) | 0.20 | 0 |
| d2.5B branches s0 / s1 / s2 | 0.29 / 0.24 / 0.31, all at step 2,045 | — | 0 |
| s0 d5B branch | 0.11 | — | 0 |

- The largest gradient norm of every 2.5B decay branch falls on **the same step (2,045)** in all three seeds. With a
  shared data order, that points to a hard batch, not to an optimization instability.
- There were no rollbacks, no skipped batches and no recipe changes.
- Preemptions: seed 0 had one, at step 3,736 (D-027). It resumed exactly, with no steps lost.
- Seed 3's trunk was stopped at step 343 by the queue reorder. It resumes from its stop checkpoint.

## 8. Compute and cost

| Item | GPU-hours | Upper bound at $3/GPU-h |
|---|---|---|
| LR sweep (4 points, incl. compile and evals) | 11.4 | $34 |
| Seed 0: 10B run + 2.5B/5B branches | ≈ 33.5 | ≈ $100 |
| P6 through Thu Dec 3, 02:30 (job 0 + s1/s2 at 2.5B + s1 trunk to 4.0B + part of the s1 5B branch) | 25.0 | $75 |
| P6 projected total (s1, s2 to 5B; s3, s4 at 2.5B) | ≈ 50 (cap 65) | ≈ $150 |

- Throughput: ≈ 103.9k tokens/s and MFU 0.346 on the H100. The Spark runs ≈ 9.7k tokens/s.
- The actual spot price is not in the run records. The CLI does not expose billing, so the owner reads it from the
  billing console (TASK_P6_E1 §2.4).

## 9. G0 (amended, TASK_P6_E1 §4.2): status

| Criterion | Status |
|---|---|
| (a) all runs completed without unresolved instability | **pass so far** (no spikes, no rollbacks; §7) |
| (b) decayed loss decreases 2.5B → 5B (seeds 0–2) and 5B → 10B (seed 0) on all four sets | seed 0: **pass** for both steps; seeds 1–2: pending (5B today) |
| (c) 5B seed SD of `val_fwe_clean` bpb < 25% of the mean 2.5B → 5B gain and of seed 0's 5B → 10B gain | **pending** (needs ≥ 2 seeds at 5B) |
| (d) | **passed** (decision 2 of TASK_P6_E1) |

- **Expected for (c):** seed 0's gains are 0.0368 (2.5B → 5B) and 0.0278 (5B → 10B) bpb. So the 5B SD must stay
  below ≈ 0.0070. The 2.5B SD is 0.0005, 14× smaller.
