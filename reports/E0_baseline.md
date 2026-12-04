# E0: baseline and noise floor (final, 2026-12-04)

> **Status: final.** P6 is complete:
> - **n = 5 at 2.5B** (seeds 0–4), **n = 3 at 5B** (seeds 0–2), seed 0 at 10B.
> - The queue order changed (D-038): seeds 1–2 went to 5B before seeds 3–4 ran at 2.5B.
> - **G0 passes** (§9). G0 rests on the 5B spread, so seeds 3–4 do not change it; they tighten the 2.5B noise floor
>   that sets the E2 promotion threshold.
> - The second pass (n = 3 at both scales, 2026-12-03) is in git history.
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
| 1 | done | done | — |
| 2 | done | done | — |
| 3 | done | — | — |
| 4 | done | — | — |

**Exactness checks (P6, `reports/p6/checks_s*.json`):**
- the step-0 batch hash
- LR at the checked steps equal to the 10B recipe
- the init fingerprint against the x86 precomputation (D-035)
- trunk resume: LR, data position and optimizer fingerprint
- branch resume: the stop probe (the step N+1 loss computed without an update) equals the branch's first step and
  the trunk's resumed step, **bit for bit**. This held at every branch point:
  - s1 and s2 at steps 1,908 and 3,816 (e.g. s2 at 3,816: 2.6811858501434327 in both);
  - s3 at 1,908 (2.808020309448242);
  - s4 at 1,908 (2.8059133617401124).
  Seed 3's trunk also resumed exactly from its step-343 stop (LR, data position and optimizer fingerprint).

## 2. Main table (per-document protocol)

| Seed | Model | val_fwe | val_fwe_clean | val_cosmo | val_web_raw | Benchmark mean |
|---|---|---|---|---|---|---|
| 0 | 2.5B | 0.8684 | 0.8775 | 0.5135 | 0.9188 | 0.456 |
| 1 | 2.5B | 0.8676 | 0.8767 | 0.5136 | 0.9177 | 0.464 |
| 2 | 2.5B | 0.8685 | 0.8776 | 0.5145 | 0.9189 | 0.464 |
| 3 | 2.5B | 0.8692 | 0.8782 | 0.5158 | 0.9194 | 0.466 |
| 4 | 2.5B | 0.8687 | 0.8778 | 0.5142 | 0.9191 | 0.463 |
| 0 | 5B | 0.8298 | 0.8407 | 0.4692 | 0.8820 | 0.484 |
| 1 | 5B | 0.8293 | 0.8403 | 0.4691 | 0.8813 | 0.494 |
| 2 | 5B | 0.8301 | 0.8409 | 0.4699 | 0.8823 | 0.491 |
| 0 | 10B | 0.8006 | 0.8129 | 0.4348 | 0.8542 | 0.506 |

- The validation columns are bits per byte. Nats and all 8 benchmarks (HellaSwag, ARC-E, ARC-C, PIQA, WinoGrande,
  OBQA, LAMBADA, SciQ) are in `E0_tables.md`.
- `val_fwe_clean` is `val_fwe` minus the 1,384 documents with more than 50% 13-gram overlap with training data
  (23,148 documents, 23.6M tokens).
- **Cross-platform check:** H100 vs Spark per-document bpb differs by ≤ 4.9e-6 and benchmarks by ≤ 0.0047 (near-tie
  flips). Reported numbers are H100.

## 3. Noise floor

n = 5 at 2.5B and n = 3 at 5B. The SD is the sample SD (ddof 1); its 95% CI comes from the chi-square distribution.

| Metric | 2.5B mean | 2.5B SD [95% CI] | 2.5B range | 5B mean | 5B SD [95% CI] | 5B range |
|---|---|---|---|---|---|---|
| val_fwe bpb | 0.8685 | 0.0006 [0.0003, 0.0017] | 0.8676–0.8692 | 0.8298 | 0.0004 [0.0002, 0.0024] | 0.8293–0.8301 |
| val_fwe_clean bpb | 0.8776 | 0.0005 [0.0003, 0.0016] | 0.8767–0.8782 | 0.8407 | 0.0003 [0.0002, 0.0019] | 0.8403–0.8409 |
| val_cosmo bpb | 0.5143 | 0.0009 [0.0006, 0.0027] | 0.5135–0.5158 | 0.4694 | 0.0004 [0.0002, 0.0028] | 0.4691–0.4699 |
| val_web_raw bpb | 0.9187 | 0.0007 [0.0004, 0.0019] | 0.9177–0.9194 | 0.8819 | 0.0005 [0.0003, 0.0031] | 0.8813–0.8823 |
| benchmark mean | 0.4626 | 0.0038 [0.0023, 0.0109] | 0.4560–0.4659 | 0.4895 | 0.0048 [0.0025, 0.0304] | 0.4841–0.4936 |

- With 3 seeds (5B) the CI of the SD is wide: its upper end is ~6.3× the point estimate. Five seeds (2.5B) narrow it
  to ~2.9×.
- Seeds 3 and 4 moved the 2.5B point estimates only slightly:
  - `val_fwe_clean`: 0.00049 → 0.00055;
  - `val_web_raw`: 0.00068 → 0.00065;
  - `val_cosmo`: 0.0006 → 0.0009 (seed 3 is the highest of the five at 0.5158).
  The upper CI ends dropped by about half.
- The bpb spread is slightly smaller at 5B than at 2.5B (SD 0.0003–0.0005 vs 0.0005–0.0009).
- **At 10B only seed 0 exists.** The 5B spread is the working estimate for 10B: SD ≈ 0.0003–0.0005 bpb.

**Seed spread relative to model differences:**
- The per-document bpb SD is 0.06–0.08% of the value.
- The mean 2.5B → 5B gain on `val_fwe_clean` is 0.0366 bpb (seeds 0–2: 0.0368, 0.0364, 0.0367), about 67 SDs of
  the 2.5B spread.
- The decay alone is worth ≈ 0.17 nats (packed `val_fwe_small`) at 10B.

## 4. Precision of each metric

2.5B, n = 5:

| Benchmark | Seed SD | Mean stderr | SD / stderr |
|---|---|---|---|
| HellaSwag | 0.0018 | 0.0048 | 0.38 |
| WinoGrande | 0.0053 | 0.0140 | 0.37 |
| LAMBADA | 0.0051 | 0.0064 | 0.79 |
| ARC-E | 0.0065 | 0.0103 | 0.64 |
| OBQA | 0.0125 | 0.0210 | 0.60 |
| PIQA | 0.0075 | 0.0110 | 0.68 |
| ARC-C | 0.0126 | 0.0130 | 0.97 |
| SciQ | 0.0139 | 0.0139 | 1.00 |

- A benchmark resolves a difference of 2 × the seed SD between two single runs only if 2·SD > 1.96·√2·stderr, that
  is SD/stderr > 1.39.
  - With five seeds, **no benchmark meets this**. With three seeds SciQ did (1.39), barely.
  - The seed SD of most benchmarks is largely their own item-sampling noise.
- For HellaSwag and WinoGrande the item-sampling error is ~2.7× the seed spread.
- **Consequence for E2:** the primary metrics are per-document bpb (`val_fwe_clean`, `val_web_raw`). Their seed SD is
  ~0.0005–0.0007, and their sampling error is negligible (23.6M tokens).
- Benchmarks enter only as a no-regression check against their own stderr (`docs/prereg/E2_screen.md` §5, rule 4).

## 5. LR sweep vs noise

- The sweep found 8e-3 better than 4e-3 by 0.004 in final packed `val_fwe_small` loss, at 1B tokens.
- The seed SD of the same metric at 2.5B is 0.0018 (n = 5, 95% CI 0.0011–0.0051). So the gap is ~2.2 seed SDs, and
  still within twice the CI's upper end.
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
| seed 3 | 3.470 | 3.124 | 3.001 | 2.968 | 2.948 | 2.7945 |
| seed 4 | 3.501 | 3.125 | 3.001 | 2.967 | 2.946 | 2.7931 |

- Seed 0's 10B curve: 3.121 (1k) → 2.818 (4k) → 2.752 (7k) → 2.579 (9,537). The decay is worth ≈ 0.17.
- The seeds differ by ≤ 0.035 at step 500 (seed 4 starts slowest) and by ≤ 0.007 from step 1,000 on.

**Packed protocol** (`E0_tables.md`, "Packed protocol"):

| Seed / model | val_fwe packed bpb | ECE | Loss, rarest decile | Loss, most frequent decile | val_long, pos 0–64 | val_long, pos 4,032–4,096 |
|---|---|---|---|---|---|---|
| s0 2.5B | 0.8759 | 0.0086 | 4.590 | 1.138 | 4.147 | 3.276 |
| s1 2.5B | 0.8751 | 0.0084 | 4.584 | 1.138 | 4.149 | 3.283 |
| s2 2.5B | 0.8760 | 0.0087 | 4.588 | 1.139 | 4.148 | 3.271 |
| s3 2.5B | 0.8767 | 0.0088 | 4.594 | 1.138 | 4.156 | 3.277 |
| s4 2.5B | 0.8762 | 0.0084 | 4.592 | 1.140 | 4.141 | 3.273 |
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
| s1 trunk to 3,815 | 0.27 (528) | 0.22 | 0 |
| s2 trunk to 3,815 | 0.39 (536) | 0.26 | 0 |
| s3 trunk to 1,907 | 0.66 (508) | 0.15 | 0 |
| s4 trunk to 1,907 | 0.27 (542) | 0.21 | 0 |
| d2.5B branches s0 / s1 / s2 / s3 / s4 | 0.29 / 0.24 / 0.31 / 0.33 / 0.22, all at step 2,045 | — | 0 |
| d5B branches s0 / s1 / s2 | 0.11 / 0.11 / 0.11, all at step 3,923 | — | 0 |

- The largest gradient norm of each decay branch falls on **the same step** in every seed: 2,045 for the five 2.5B
  branches and 3,923 for the three 5B branches. With a shared data order, that points to hard batches, not to an
  optimization instability.
- There were no rollbacks, no skipped batches and no recipe changes.
- Preemptions: seed 0 had one, at step 3,736 (D-027). It resumed exactly, with no steps lost.
- Seed 3's trunk was stopped at step 343 by the queue reorder (D-038). It resumed from its stop checkpoint on Thu
  13:55. Its warmup peak of 0.66 at step 508 recovered at once; it is the largest of the five trunks, and below seed
  0's clipped 2.00.

## 8. Compute and cost

| Item | GPU-hours | Upper bound at $3/GPU-h |
|---|---|---|
| LR sweep (4 points, incl. compile and evals) | 11.4 | $34 |
| Seed 0: 10B run + 2.5B/5B branches | ≈ 33.5 | ≈ $100 |
| P6 to the 5B milestone (job 0; s1, s2 to 2.5B and 5B with evals), Thu 13:55 | 36.4 | $109 |
| P6 total (VM up continuously from Wed 01:29 to the final stop on Fri 04:30; s3, s4 at 2.5B included) | 51.0 (cap 65) | $153 |

- Throughput: ≈ 103k tokens/s and MFU ≈ 0.343 on the H100. The Spark runs ≈ 9.7k tokens/s.
- The actual spot price is not in the run records. The CLI does not expose billing, so the owner reads it from the
  billing console (TASK_P6_E1 §2.4).
- Budget checkpoint: `reports/p6/budget_checkpoint.md` (posted Thu 04:50; the owner did not stop s3/s4).

## 9. G0 (amended, TASK_P6_E1 §4.2): **PASS**

| Criterion | Result |
|---|---|
| (a) all runs completed without unresolved instability | **pass** (no spikes, no rollbacks; §7) |
| (b) decayed loss decreases 2.5B → 5B (seeds 0–2) and 5B → 10B (seed 0) on all four sets | **pass** (all 4 checks; e.g. `val_fwe_clean` 0.8775 → 0.8407 → 0.8129 for s0) |
| (c) 5B seed SD of `val_fwe_clean` bpb < 25% of the mean 2.5B → 5B gain and of seed 0's 5B → 10B gain | **pass**: SD 0.00031 vs 25% × 0.0366 = 0.0092 and 25% × 0.0278 = 0.0070 (22× below the tighter limit) |
| (d) | **passed** (decision 2 of TASK_P6_E1) |

- Even the upper end of the SD's 95% CI (0.0019) is below 0.0070.
- Seeds 3–4 do not enter G0. They refine the 2.5B noise floor and the E2 promotion threshold
  (`docs/prereg/E2_screen.md` §5): `val_fwe_clean` SD 0.00055 and `val_web_raw` SD 0.00065 at n = 5.
