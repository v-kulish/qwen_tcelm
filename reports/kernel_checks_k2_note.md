# Note for the planning agent: kernel check K-2 (2026-12-08, 00:40)

**K-2 is descriptive: no rule decides anything.**
**Result:** no departure layer. As a population, generated blocks sit at the human-vs-human noise floor in the mean
and covariance of `s0_10B_d`'s states, at every depth.
**Details:** `reports/kernel_checks.md` (K-2 section), `reports/kernel_checks_metrics.json`,
`reports/figures/kernel_k2_bw_ratio.png`.

## Numbers

BW² against gold, as a multiple of the gold-vs-gold split-half floor, at layers 4–28. Matched samples: 2,000 contexts per
side.

| Part | T4 (own samples) | Held-out generator (`s1_5B_d`) | Gold OOD (scale reference) |
|---|---|---|---|
| full | 1.01–1.09 | 1.02–1.13 | 1.83–4.77 (> 3 from layer 12) |
| slow (block mean − context mean) | 1.00–1.01 | 1.00–1.02 | 1.21–1.54 |
| fast (within-block variation) | 1.05–1.09 | 1.06–1.13 | 1.65–3.64 (> 3 from layer 24) |

**Departure layer** (first layer > 3 × floor): none, in any part, for either generator.

## What is there

- **A small excess, mid-depth, in the fast part, and almost all covariance.**
  - It peaks at layer 16, then shrinks toward layer 28.
  - For T4, no bootstrap interval excludes 0.
  - For the held-out generator, the excess is above 0 at layer 16 (full and fast) and layer 12 (fast). That is 3 of
    42 intervals.
- **Held-out is further from gold than T4 at every layer.** This matches E7's two-way accuracies: 0.706 for the
  held-out generator, 0.651 for T4.
- **Reading:**
  - E7's energy heads separate generated from human blocks.
  - These marginal moments do not, so the signal is per context or beyond second moments.
  - For E8: a population-level moment-matching or BW objective on block states would have almost nothing to correct.

## One procedural change (prereg amendment 2, post hoc, committed before its output)

- **The problem:** the pre-registered bootstrap resamples contexts with replacement.
  - The duplicates roughly double every BW² (bootstrap floor ≈ 1.96 × the point floor).
  - So its percentile CIs do not even contain the point estimates.
- **The fix:**
  - The same 500 draws (checked identical) are re-run, keeping each replicate's excess over its own floor; the shared
    bias cancels there.
  - The report's intervals are these.
  - The original CIs stay in the metrics file, flagged.
- **What it does not change:** the point estimates and the departure-layer rule.

## Cost and next

- **K-2:** 37 min, plus 18 min for the amendment's bootstrap.
- **K-1 + K-2 ≈ 3.7 Spark-hours,** under the 6-hour line.
- **K-3** (optional; BW across depth and training) is queued now, since the Spark is otherwise idle. Its section
  follows in the report, without a separate note unless something stands out.
