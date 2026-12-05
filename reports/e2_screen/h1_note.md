# Note: H1 (E2 run 3, λ_ref) verdict (2026-12-04, 19:10)

Under the single-seed policy (D-057), committed before this eval existed.

**Verdict: NEGATIVE.** Run 4 (λ_ref / 4, H2) started automatically at 19:05. Runs 1 and 2 (the controls) and run 3's
replication do not run.

| Per-document bpb (decayed, d2.5B) | Run 3 | Baseline mean (5 seeds) | Δ | T | Baseline range |
|---|---|---|---|---|---|
| `val_fwe_clean` | 0.88063 | 0.87757 | **+0.00305** (2.8 T) | 0.00110 | 0.87672–0.87822 |
| `val_web_raw` | 0.92201 | 0.91875 | **+0.00326** (2.5 T) | 0.00130 | 0.91765–0.91936 |

- **Against seed 0** (same init and data order): +0.00309 and +0.00323 on the aggregate sets. The paired-document Δ
  with CI and per-position bpb follow from S-c, queued on the Spark (`s_c_e2r3_d2p5B`).
- **Run 3 is above all five baseline seeds on both sets.**
- **Benchmarks (no-regression):** mean of 8 tasks 0.4637 vs the baseline's 0.4626 ± 0.0038; no task below 2 SD. Lowest:
  LAMBADA −0.0086 (1.7 SD), SciQ −0.015 (1.1 SD).
- **Pairing check (decisions §2.4): yes.** Run 3's decay branch has its largest gradient norm at **step 2,045**
  (0.296), the same step as all five baseline seeds (0.22–0.33).

**Convention line (decisions §2.3).** The conventions differ, and the dose is recomputed:
- The trainer's N1 dose: global-batch mean gradients, λ included, sum-convention aux loss, per group (backbone,
  layers).
- The 0.07 target: median over 4-sequence micro-batches, backbone group, λ included.
- At the calibration point the two batch conventions differ by k_cal = 1.57; in run 3 at step 1,907 by 2.79 (D-053
  Amendment 2).

**Realized dose (exploratory table)**, every number with its group, batch convention and λ included:

| Arm | Backbone, global batch | Backbone, median per micro-batch | Layers, global batch | Layers, median per micro-batch |
|---|---|---|---|---|
| Run 3, trunk (steps 500–1,750, 6 monitor steps) | 0.109 | 0.054 at step 1,907 (4-seq micro-batches, measured) | 0.176 | 0.069 at step 1,907 |
| Run 3, decay (steps 2,000 and 2,250) | 0.175 | 0.066 (8-seq micro-batches, logged) | 0.287 | 0.089 |
| Δ bpb vs baseline mean | +0.0031 (`val_fwe_clean`), +0.0033 (`val_web_raw`) | | | |

**Gradient conflict:** cos(∇aux, ∇CE) on the global batch is −0.24 at step 1,907 (one batch). The decay branch logs
+0.05 (step 2,000) and −0.25 (step 2,250), on the backbone group. The sign varies from step to step, so a mean over
run 4's 20+ monitor steps will be more telling than single steps.

**Next on E2:**
- Run 4 (H2), ≈ 7.8 GPU-h, ends ≈ 03:00 Sat. Then H3 (R2-A with the controller): code and tests are done; its smoke
  test (P5) is queued on the Spark.
- S-f (per-token conflict) runs on the Spark before N7.

## Addendum 2026-12-04 20:45: token-equivalent (TE) readout (descriptive; changes no verdict)

**Trunk shape: below the band at every point, flat (TE 0.961 at step 500 → 0.956 at 1,907): cost.** Run 3 needs
about 3–5% more tokens than the baseline mean throughout the trunk, and the lag does not shrink.

| Point | `val_fwe_small` / `val_fwe_clean` | `val_web_raw_small` / `val_web_raw` | Baseline seeds, leave-one-out range |
|---|---|---|---|
| Trunk, step 500 | 0.961 | 0.963 | 0.962–1.026 / 0.961–1.032 |
| Trunk, step 1,000 | 0.967 | 0.958 | 0.990–1.019 / 0.989–1.021 |
| Trunk, step 1,500 | 0.967 | 0.960 | 0.996–1.014 / 0.992–1.018 |
| Trunk, step 1,907 (n = 4 seeds) | 0.956 | 0.953 | 0.986–1.010 / 0.990–1.012 |
| Decayed, 2.5B tokens (extrapolated) | 0.944 (−5.6% tokens) | 0.941 (−5.9%) | 0.985–1.020 / 0.986–1.026 |

- **Why TE stays flat although the bpb gap shrinks.** The gap does halve (vs seed 0: +0.0071 at step 500 → +0.0031 at
  1,500 on `val_fwe_small`; vs the 5-seed mean: +0.0093 → +0.0034). But the baseline curve flattens at the same rate:
  its slope per unit of log tokens falls from 0.24 bpb (steps 250–500) to 0.10 (1,250–1,500) and 0.08 (1,750–1,907).
  A constant lag in log tokens therefore shows up as a shrinking bpb gap. Run 3 is not catching up.
- **Band:** run 3 is below the leave-one-out range at every trunk step from 750 on; at step 500 it sits at the range's
  lower edge, where the range is wide.
- **Decayed point:** run 3 is worse than the decayed 2.5B baseline, so its TE is extrapolated with the 2.5B → 5B slope.
- **Details:**
  - Step 250 has no TE, because the baseline curve starts there and run 3 is worse than its first point.
  - Step 1,907 has 4 seeds, because seed 0's 10B run has no eval there. Filling seed 0 by log-token interpolation
    leaves TE unchanged at three decimals.
- **Files:** `reports/h1_run3/te_readout.json`, `reports/h1_run3/te_h1_run3.png`, row in `reports/te_summary.md`.

## Addendum 2026-12-05 02:45: S-c, paired documents and per-position bpb (prereg "every arm reports")

**Paired documents vs seed 0** (same init and data order; per-document totals; 1,000-sample document bootstrap):

| Set | Δ vs seed 0 | 95% CI (documents) | Δ vs seeds 1–4 (same documents) |
|---|---|---|---|
| `val_fwe_clean` (23,148 docs) | **+0.00309** | +0.00299 … +0.00319 | +0.00391, +0.00304, +0.00241, +0.00282 |
| `val_web_raw` (32,412 docs) | **+0.00323** | +0.00314 … +0.00332 | +0.00435, +0.00314, +0.00264, +0.00293 |

The CI covers document sampling only, not seed-to-seed variation; the seed-to-seed spread is in the last column.

**Per-position bpb vs the 5-seed baseline:**

| Position bin | `val_fwe_clean` Δ (share of total) | `val_web_raw` Δ (share of total) |
|---|---|---|
| [0, 32) | +0.00232 (2%) | +0.00229 (3%) |
| [32, 128) | +0.00261 (8%) | +0.00295 (11%) |
| [128, 512) | +0.00298 (29%) | +0.00321 (33%) |
| [512, end) | +0.00321 (60%) | +0.00344 (54%) |
| all | +0.00305 | +0.00326 |

**Reading:**
- In every bin on both sets, run 3 is above all five seeds.
- The cost grows slightly with position, from +0.0023 near the document start to +0.0032–0.0034 after 512 tokens.
- Most of the total comes from later positions because they hold most of the bytes.
- No bin is unaffected, so the cost is spread across the document rather than tied to the document start.

**File:** `reports/e2_screen/h1_sc_per_position.json`.
