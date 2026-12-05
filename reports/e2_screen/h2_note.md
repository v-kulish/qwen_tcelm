# Note: H2 (run 4, λ_ref / 4) verdict (2026-12-05, 03:30)

**Verdict: NEUTRAL** (D-057 single-seed rule; gate record of 01:54 UTC). No replication follows. H3 (R2-A with the
dose controller) started automatically at 02:55. H4 (A-1) follows H3 in the queue.

| Per-document bpb (decayed, d2.5B) | Run 4 | Baseline mean (5 seeds) | Δ | T | Baseline range |
|---|---|---|---|---|---|
| `val_fwe_clean` | 0.87846 | 0.87757 | **+0.00089** (0.8 T) | 0.00110 | 0.87672–0.87822 |
| `val_web_raw` | 0.91969 | 0.91875 | **+0.00094** (0.7 T) | 0.00130 | 0.91765–0.91936 |

- **Against seed 0** (same init and data order): +0.00092 and +0.00091.
- **Run 4 is above all five baseline seeds on both sets**, by less than T. It is neutral under the rule, but its sign
  is the same as run 3's.
- **Benchmarks (no-regression):**
  - Mean of 8 tasks: 0.4597 vs the baseline's 0.4626 ± 0.0038 (−0.8 SD).
  - No task is below 2 SD. Lowest: OpenBookQA −1.9 SD, PIQA −1.1 SD, SciQ −1.1 SD. Highest: WinoGrande +2.2 SD.
- **Pairing check: yes.** The decay branch's largest gradient norm is at step 2,045 (0.340), the same step as run 3
  and all five baseline seeds.

## Dose response (runs 3 and 4; the same future-state target)

Every dose is the backbone group's global-batch ratio, λ included, as logged by the trainer's dose monitor:

| Arm | λ | Realized dose, trunk (mean of steps 500–1,750) | Median per micro-batch, backbone, λ included | Δ `val_fwe_clean` | Δ `val_web_raw` |
|---|---|---|---|---|---|
| Run 3 | λ_ref = 0.0952 | 0.109 | 0.054 (4-seq. micro-batches, measured at step 1,907) | +0.00305 | +0.00326 |
| Run 4 | λ_ref / 4 = 0.0238 | 0.024 | 0.015 (8-seq. micro-batches, logged at step 1,750) | +0.00089 | +0.00094 |

- **Scaling:** a quarter of the λ (a 4.6× lower realized dose) gives a 3.4–3.5× smaller cost. The cost shrinks
  roughly in proportion to the dose.
- **Reading (descriptive, two points):** there is no sign of a dose at which this target helps. Lowering λ only
  shrinks the cost.
- **Decay phase (run 4):** realized dose 0.038 at step 2,000 and 0.063 at 2,250 (global batch); per-micro-batch median
  0.017 (8-sequence micro-batches, logged).

**Gradient conflict, backbone, global batch, one batch per monitor step:**
- **Trunk:** cos(∇aux, ∇CE) is −0.51 at step 500, then between −0.03 and +0.02 at steps 750–1,750 (mean over 500–1,750:
  −0.09). The same pattern holds for the layers group.
- **Decay branch:** +0.13 at step 2,000 and −0.11 at step 2,250.
- After the early part of training, run 4's two gradients are close to orthogonal on these single batches.

## Token-equivalent readout (descriptive; changes no verdict)

**Trunk shape: ends below the band, flat (TE 0.990 at step 500 → 0.990 at 1,907): cost.** Run 4 needs about 1% more
tokens than the baseline mean throughout the trunk. It sits at or just below the lower edge of the seed range from step
750 on.

| Point | `val_fwe_small` / `val_fwe_clean` | `val_web_raw_small` / `val_web_raw` | Seed range (leave-one-out) |
|---|---|---|---|
| Trunk, step 500 | 0.990 | 0.989 | 0.962–1.026 / 0.961–1.032 |
| Trunk, step 1,000 | 0.988 | 0.990 | 0.990–1.019 / 0.989–1.021 |
| Trunk, step 1,500 | 0.989 | 0.982 | 0.996–1.014 / 0.992–1.018 |
| Trunk, step 1,907 (n = 4 seeds) | 0.990 | 0.987 | 0.986–1.010 / 0.990–1.012 |
| Decayed, 2.5B tokens (extrapolated) | 0.984 (−1.6% tokens) | 0.982 (−1.8%) | 0.985–1.020 / 0.986–1.026 |

- Run 3 for comparison: trunk 0.96, decayed 0.94.
- **Step 250 has no TE.** Run 4 was worse than the baseline's first point because of a short training-loss spike in
  the LR warmup (steps 240–270; train CE 4.11 vs seed 0's 3.98 at step 250). It was back on the baseline by step 280.
- **Files:** `reports/h2_run4/te_readout.json`, `reports/h2_run4/te_h2_run4.png`, row in `reports/te_summary.md`.

## Next

- **H3** (E2 round 2, R2-A with the realized-dose controller): step 131 at 03:18 (10.5 s/step). The trunk ends ≈ 08:30,
  the decay ≈ 10:00, the eval and verdict ≈ 10:45.
- **Context for H3:** its controller target D* = 0.110 (global batch, backbone, λ included) equals run 3's realized
  trunk dose (0.109). H3 uses a different target (next-block residuals), so run 3's cost at that dose does not carry
  over directly.
- **H4** (A-1 context register) follows H3 automatically: GPU test, smoke and queue entry are done.

## Addendum 2026-12-05 05:30: S-c, paired documents and per-position bpb

**Paired documents vs seed 0** (same init and data order; per-document totals; 1,000-sample document bootstrap):

| Set | Δ vs seed 0 | 95% CI (documents) | Δ vs seeds 1–4 (same documents) | Δ vs run 3 |
|---|---|---|---|---|
| `val_fwe_clean` | **+0.00092** | +0.00082 … +0.00101 | +0.00174, +0.00087, +0.00024, +0.00065 | −0.00217 |
| `val_web_raw` | **+0.00091** | +0.00082 … +0.00101 | +0.00204, +0.00082, +0.00033, +0.00061 | −0.00232 |

- The CI covers document sampling only. Against the individual seeds, run 4 is worse than all five on both sets, by
  +0.0002 to +0.0020.

**Per-position bpb vs the 5-seed baseline** (Δ, share of the total Δ; run 3's Δ in the same bin for comparison):

| Position bin | `val_fwe_clean` | `val_web_raw` |
|---|---|---|
| [0, 32) | +0.00035 (1%); run 3 +0.00232 | +0.00076 (3%); run 3 +0.00229 |
| [32, 128) | +0.00093 (10%); run 3 +0.00261 | +0.00097 (12%); run 3 +0.00295 |
| [128, 512) | +0.00095 (32%); run 3 +0.00298 | +0.00095 (34%); run 3 +0.00321 |
| [512, end) | +0.00087 (56%); run 3 +0.00321 | +0.00094 (51%); run 3 +0.00344 |
| all | +0.00088 | +0.00094 |

**Reading:**
- Above 32 tokens, run 4's cost is flat at ≈ +0.0009 and is above all five seeds in every bin.
- At positions 0–32 on `val_fwe_clean` it is inside the seed range (+0.00035).
- Run 3's cost is 2.8–3.7× run 4's in each bin above 32 tokens, close to the 3.4× of the totals. Cutting λ
  to a quarter (a 4.6× lower realized dose) shrinks the cost about evenly across positions.

**File:** `reports/e2_screen/h2_sc_per_position.json`.
