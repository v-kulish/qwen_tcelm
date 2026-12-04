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
