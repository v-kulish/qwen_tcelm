# Kernel checks: K-1, K-1b, K-2, K-3, K-1′ and the K-3 fingerprints

- **Task:** the planner's `TASK_kernel_checks_2026-12-07.md`; K-1′ and the fingerprints from its answers,
  `TASK_answers_kernel_checks_2026-12-08.md` §3–§4.
- **Preregistration:** `docs/prereg/kernel_checks.md`.
  - Amendment 1 (per-block feature scaling; the RFF test): committed before any analysis output.
  - Amendment 2 (K-2's bootstrap): post hoc, descriptive.
  - Amendment 3 (K-1′ and the fingerprints): committed before their output.
  - Amendment 4 (K-1′'s linear increment at every γ): post hoc, descriptive.
- **Code:** `src/tcelm/analysis/kernel.py`, `src/tcelm/analysis/kernel_checks.py`, `scripts/kernel_checks_report.py`;
  CPU tests `tests/test_kernel.py` (14 pass).
- **Outputs:** `reports/kernel_checks_metrics.json`, `reports/figures/kernel_*.png`. Raw stage outputs stay in
  `analysis_cache/kernel/` (not in git).
- **Machine:** the Spark, through the shared queue, below the swe Stage-1 jobs.

| Item | Rule | Verdict |
|---|---|---|
| K-1 | pre-registered readout rules, decision layers 20 / 24 / 28 | **inconclusive** (no nonlinear lookahead) |
| K-1b | G(k) ≥ 0.01 for some k ≥ 4 at L24 or L28, in all five seeds | **no kernel history gain** |
| K-2 | descriptive (departure layer = first layer > 3 × floor) | **no departure layer**; generated ≈ floor (1.00–1.13 ×) |
| K-3 | descriptive, optional | attention blocks move the state distribution most; training shifts more than it reshapes as it goes on |
| K-1′ | Amendment 3: nonlinear increments ≤ 0.005 and ≤ 1.5 × Δ_lin (shallow), or ≥ 0.005 and ≥ 3 × Δ_lin (lookahead), k = 4, 8 | **inconclusive** (no nonlinear lookahead; the k = 8 ratio bound fails at 5 cells, all ≤ 0.0008; 1 at matched γ) |
| K-3 fingerprints | descriptive (Amendment 3) | S1's final step is 5.4 × larger, not smaller; H4 and H6 inside the seed band, each with one structured departure |

---

## K-1. Is "lookahead is one token deep" a linear-probe limit?

**Question.** A1 found that the state adds ΔR² ≈ 0.02 to a running mean of past states at k = 1, and ≤ 0.002 at
k ≥ 4, with linear ridge readouts. Does a nonlinear (RBF kernel) readout find lookahead that the linear one misses?

**Set-up** (full detail in the prereg):
- **Models and layers:** `s0_2.5B_d` and `s0_10B_d` at layers 12–28; seeds 1–4 (2.5B) at layers 24 and 28;
  `s0_init` at layer 28.
- **Data:** `probe_id`, 1,200 / 300 / 500 train / val / test documents, positions 32–495.
- **Coordinates:** whitened PCA-256, refitted per model and layer on the train documents.
- **History:** EMA with γ = 0.95 (the task's value): m_t of z, μφ_t of φ(z).
- **Kernel readout:** random Fourier features for the RBF kernel; σ ∈ {0.5, 1, 2} × the median pairwise distance,
  chosen on validation; final D = 8,192 (see convergence below).
- **Ridge** from sufficient statistics, λ chosen on validation; test R², variance-weighted over the 256 dimensions.
- **Measures:** Δ_lin(k) = R²([z; m]) − R²(m); Δ_ker(k) = R²([φ(z); μφ]) − R²(μφ); targets z_{t+k}.

### Rule (pre-registered)

Decision layers 20, 24 and 28; raw targets z_{t+k}.
- **"Shallow, confirmed":** Δ_ker(4) ≤ 0.005 and Δ_ker(8) ≤ 0.005 at layers 20, 24 and 28 for `s0_2.5B_d` and
  `s0_10B_d`, and at layers 24 and 28 in all five 2.5B seeds.
- **"Nonlinear lookahead":** at some layer L, Δ_ker(4) ≥ 0.01 **and** Δ_ker(4) ≥ 3 × Δ_lin(4), in every 2.5B seed
  tested at L (seed 0 at L20; seeds 0–4 at L24 and L28).
- **Otherwise "inconclusive".**
- **Shuffled-target control:** kernel R² < 0.005 for every target at every model and layer, or K-1 stops.

### Verdict: inconclusive — no nonlinear lookahead

- **"Nonlinear lookahead" fails on the ratio.** Δ_ker(4) / Δ_lin(4) is 1.11–1.14 at every decision layer, in every
  seed (the rule needs ≥ 3). The first condition, Δ_ker(4) ≥ 0.01, holds everywhere (0.022–0.029).
- **"Shallow, confirmed" fails on the bound.** Δ_ker(4) = 0.022–0.029 and Δ_ker(8) = 0.0055–0.0073, both above 0.005
  at every decision layer.
- **Why both fail:** the *linear* increment is already above 0.005: Δ_lin(4) = 0.020–0.026 and
  Δ_lin(8) = 0.0059–0.0075.
  - The 0.005 bound came from A1's ≤ 0.002, measured on residual targets with γ chosen on validation.
  - With the task's γ = 0.95 and raw targets, the linear baseline is about 10× A1's.
  - In A1's own setting this pipeline reproduces A1: residual target e_{t+4}, γ chosen on N7's grid (0.5),
    Δ_lin(4) = 0.0012–0.0018 at layers 20–28 (A1: ≤ 0.002).
  - With γ chosen on N7's grid but the raw target, Δ_lin(4) = 0.0048–0.0073 at the decision layers (γ = 0.8). Most of
    the γ = 0.95 increment is recent-token information that a faster running mean already carries, not lookahead.
- **Controls pass.** Shuffled-target kernel R² is at most +0.0014 at any model and layer (rule: < 0.005). The untrained
  model (`s0_init`, L28) has |Δ| ≤ 0.002 at every target, kernel and linear alike.

### What the kernel adds beyond linear (descriptive)

Δ_ker(k) − Δ_lin(k), layers 24 and 28, all five 2.5B seeds:

| k | 1 | 2 | 4 | 8 | 16 | block |
|---|---|---|---|---|---|---|
| Δ_ker − Δ_lin | +0.021 … +0.027 | +0.009 … +0.011 | +0.0027 … +0.0033 | −0.0004 … −0.0002 | −0.0006 … 0.0000 | +0.0049 … +0.0055 |

- The kernel's extra reach is at k = 1–2: a nonlinear readout of the current state predicts the next one or two
  states better. From k = 4 on it adds ≈ 0.003, and nothing at k ≥ 8.
- The full kernel readout [φ(z); μφ] beats the full linear one [z; m] by 0.005–0.008 at k = 4 and 0.002–0.003 at k = 8.
  Most of that comes from the history: μφ beats m by 0.003–0.005 at k = 4.
- The block target (mean of the next 16 states minus m_t) gains most from the kernel: +0.016–0.020 in full-readout R²,
  of which +0.011–0.015 is the kernel history alone.

### Readout family and convergence

- **Readout family:** n ≈ 557,000 train rows ≫ D, so the readout is a random-features regression with D = 8,192
  nonlinear features (Amendment 1), not a kernel ridge over all rows. The verdict covers this family.
- **Stability check (D = 4,096 → 8,192, an independent draw), over all 19 model-layers:**

| target | k = 1 | k = 2 | k = 4 | k = 8 | k = 16 | block |
|---|---|---|---|---|---|---|
| max change in Δ_ker | 0.0104 | 0.0048 | 0.0011 | 0.0007 | 0.0011 | 0.0020 |
| max change in G | 0.0012 | 0.0015 | 0.0013 | 0.0010 | 0.0005 | 0.0041 |

  - Every trained model-layer counts as "not converged" under the 0.002 tolerance (18 of 19; `s0_init` converged at
    D = 4,096). The movers are Δ_ker at k = 1–2 and block G. Per the prereg, the D = 8,192 values are used.
  - At k = 4, Δ_ker rises by ≈ 0.001 when D doubles. Reaching 3 × Δ_lin(4) would need Δ_ker(4) ≈ 0.07, a further
    rise of ≈ 0.045, so the ratio verdict does not hinge on D.
- **Bandwidth:** validation picks σ = 2 × σ_med (the top of the grid) at layers 16–28, and 1 × at layer 12. The
  validation score is flat between 1 × and 2 × (0.2479 vs 0.2495, `s0_2.5B_d` L24); the narrowest kernel (0.5 ×) does
  worse. The kernel that validation prefers is the smoothest on the grid.

### Tables

**Raw targets** (D = final readout size; D-change = largest change from D = 4,096 to 8,192 over Δ_ker and G; shuffled max = largest shuffled-target kernel R²):

| Model | Layer | σ | D | Δ_lin(1) | Δ_ker(1) | Δ_lin(4) | Δ_ker(4) | Δ_lin(8) | Δ_ker(8) | Δ_ker(16) | G(4) | G(8) | G(16) | shuffled max | D-change |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s0_2.5B_d | 12 | ×1 | 8192 | +0.0929 | +0.1169 | +0.0074 | +0.0090 | +0.0015 | +0.0014 | -0.0003 | -0.0000 | +0.0013 | +0.0013 | +0.0002 | 0.0080 |
| s0_2.5B_d | 16 | ×2 | 8192 | +0.1310 | +0.1598 | +0.0159 | +0.0178 | +0.0042 | +0.0031 | -0.0003 | +0.0033 | +0.0029 | +0.0020 | -0.0005 | 0.0101 |
| s0_2.5B_d | 20 | ×2 | 8192 | +0.1625 | +0.1912 | +0.0250 | +0.0281 | +0.0073 | +0.0068 | +0.0009 | +0.0028 | +0.0027 | +0.0019 | -0.0025 | 0.0104 |
| s0_2.5B_d | 24 | ×2 | 8192 | +0.1384 | +0.1650 | +0.0226 | +0.0256 | +0.0068 | +0.0066 | +0.0010 | +0.0025 | +0.0026 | +0.0019 | -0.0032 | 0.0088 |
| s0_2.5B_d | 28 | ×2 | 8192 | +0.1197 | +0.1414 | +0.0201 | +0.0230 | +0.0060 | +0.0056 | +0.0012 | +0.0020 | +0.0021 | +0.0014 | -0.0036 | 0.0070 |
| s0_10B_d | 12 | ×1 | 8192 | +0.0927 | +0.1149 | +0.0083 | +0.0102 | +0.0018 | +0.0017 | -0.0004 | -0.0006 | +0.0012 | +0.0013 | +0.0014 | 0.0076 |
| s0_10B_d | 16 | ×2 | 8192 | +0.1302 | +0.1566 | +0.0166 | +0.0187 | +0.0045 | +0.0035 | -0.0003 | +0.0033 | +0.0030 | +0.0021 | -0.0000 | 0.0094 |
| s0_10B_d | 20 | ×2 | 8192 | +0.1648 | +0.1918 | +0.0258 | +0.0288 | +0.0074 | +0.0070 | +0.0009 | +0.0026 | +0.0026 | +0.0019 | -0.0027 | 0.0100 |
| s0_10B_d | 24 | ×2 | 8192 | +0.1391 | +0.1625 | +0.0230 | +0.0258 | +0.0068 | +0.0065 | +0.0015 | +0.0017 | +0.0018 | +0.0012 | -0.0033 | 0.0077 |
| s0_10B_d | 28 | ×2 | 8192 | +0.1186 | +0.1371 | +0.0203 | +0.0227 | +0.0060 | +0.0056 | +0.0016 | +0.0013 | +0.0014 | +0.0008 | -0.0036 | 0.0058 |
| s1_2.5B_d | 24 | ×2 | 8192 | +0.1392 | +0.1654 | +0.0241 | +0.0274 | +0.0075 | +0.0073 | +0.0012 | +0.0026 | +0.0027 | +0.0019 | -0.0031 | 0.0088 |
| s1_2.5B_d | 28 | ×2 | 8192 | +0.1192 | +0.1410 | +0.0200 | +0.0228 | +0.0059 | +0.0056 | +0.0011 | +0.0020 | +0.0021 | +0.0015 | -0.0036 | 0.0069 |
| s2_2.5B_d | 24 | ×2 | 8192 | +0.1397 | +0.1644 | +0.0237 | +0.0267 | +0.0072 | +0.0069 | +0.0015 | +0.0021 | +0.0021 | +0.0014 | -0.0031 | 0.0081 |
| s2_2.5B_d | 28 | ×2 | 8192 | +0.1183 | +0.1393 | +0.0197 | +0.0224 | +0.0059 | +0.0055 | +0.0013 | +0.0019 | +0.0020 | +0.0012 | -0.0035 | 0.0068 |
| s3_2.5B_d | 24 | ×2 | 8192 | +0.1376 | +0.1623 | +0.0226 | +0.0256 | +0.0069 | +0.0066 | +0.0015 | +0.0020 | +0.0019 | +0.0013 | -0.0031 | 0.0081 |
| s3_2.5B_d | 28 | ×2 | 8192 | +0.1198 | +0.1412 | +0.0205 | +0.0233 | +0.0061 | +0.0057 | +0.0012 | +0.0019 | +0.0020 | +0.0014 | -0.0036 | 0.0070 |
| s4_2.5B_d | 24 | ×2 | 8192 | +0.1399 | +0.1646 | +0.0241 | +0.0274 | +0.0074 | +0.0072 | +0.0015 | +0.0023 | +0.0022 | +0.0015 | -0.0034 | 0.0080 |
| s4_2.5B_d | 28 | ×2 | 8192 | +0.1188 | +0.1403 | +0.0201 | +0.0229 | +0.0060 | +0.0056 | +0.0012 | +0.0020 | +0.0021 | +0.0014 | -0.0036 | 0.0069 |
| s0_init | 28 | ×2 | 4096 | +0.0016 | +0.0018 | -0.0001 | -0.0003 | -0.0001 | -0.0004 | -0.0004 | -0.0000 | -0.0000 | -0.0001 | -0.0010 | 0.0005 |

**Block target (R2-A) and residual targets (A1), γ = 0.95;** last column: Δ_lin(4) on the raw target with γ chosen on N7's grid (descriptive):

| Model | Layer | block Δ_lin | block Δ_ker | block G | res Δ_lin(1) | res Δ_ker(1) | res Δ_lin(4) | res Δ_ker(4) | res Δ_lin(8) | res Δ_ker(8) | Δ_lin(4), γ grid (γ) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| s0_2.5B_d | 12 | +0.0201 | +0.0229 | +0.0011 | +0.0986 | +0.1230 | +0.0075 | +0.0090 | +0.0014 | +0.0011 | +0.0046 (0.9) |
| s0_2.5B_d | 16 | +0.0366 | +0.0393 | +0.0121 | +0.1404 | +0.1696 | +0.0162 | +0.0178 | +0.0041 | +0.0026 | +0.0051 (0.8) |
| s0_2.5B_d | 20 | +0.0518 | +0.0562 | +0.0085 | +0.1840 | +0.2132 | +0.0278 | +0.0305 | +0.0079 | +0.0068 | +0.0073 (0.8) |
| s0_2.5B_d | 24 | +0.0509 | +0.0562 | +0.0088 | +0.1680 | +0.1934 | +0.0271 | +0.0298 | +0.0081 | +0.0075 | +0.0060 (0.8) |
| s0_2.5B_d | 28 | +0.0473 | +0.0526 | +0.0070 | +0.1497 | +0.1730 | +0.0253 | +0.0277 | +0.0075 | +0.0078 | +0.0050 (0.8) |
| s0_10B_d | 12 | +0.0207 | +0.0238 | +0.0003 | +0.0994 | +0.1217 | +0.0087 | +0.0103 | +0.0018 | +0.0015 | +0.0050 (0.9) |
| s0_10B_d | 16 | +0.0365 | +0.0397 | +0.0119 | +0.1413 | +0.1683 | +0.0174 | +0.0192 | +0.0046 | +0.0032 | +0.0048 (0.8) |
| s0_10B_d | 20 | +0.0528 | +0.0571 | +0.0082 | +0.1879 | +0.2131 | +0.0291 | +0.0316 | +0.0083 | +0.0073 | +0.0072 (0.8) |
| s0_10B_d | 24 | +0.0524 | +0.0572 | +0.0060 | +0.1720 | +0.1956 | +0.0285 | +0.0309 | +0.0085 | +0.0086 | +0.0058 (0.8) |
| s0_10B_d | 28 | +0.0484 | +0.0530 | +0.0047 | +0.1508 | +0.1717 | +0.0262 | +0.0280 | +0.0078 | +0.0084 | +0.0048 (0.8) |
| s1_2.5B_d | 24 | +0.0532 | +0.0585 | +0.0090 | +0.1674 | +0.1922 | +0.0287 | +0.0316 | +0.0088 | +0.0080 | +0.0064 (0.8) |
| s1_2.5B_d | 28 | +0.0470 | +0.0525 | +0.0073 | +0.1488 | +0.1720 | +0.0251 | +0.0275 | +0.0074 | +0.0077 | +0.0049 (0.8) |
| s2_2.5B_d | 24 | +0.0526 | +0.0576 | +0.0069 | +0.1689 | +0.1929 | +0.0284 | +0.0310 | +0.0085 | +0.0082 | +0.0062 (0.8) |
| s2_2.5B_d | 28 | +0.0468 | +0.0521 | +0.0067 | +0.1483 | +0.1710 | +0.0248 | +0.0270 | +0.0074 | +0.0077 | +0.0048 (0.8) |
| s3_2.5B_d | 24 | +0.0516 | +0.0565 | +0.0065 | +0.1684 | +0.1928 | +0.0275 | +0.0300 | +0.0082 | +0.0081 | +0.0060 (0.8) |
| s3_2.5B_d | 28 | +0.0477 | +0.0531 | +0.0069 | +0.1498 | +0.1728 | +0.0258 | +0.0282 | +0.0076 | +0.0079 | +0.0051 (0.8) |
| s4_2.5B_d | 24 | +0.0534 | +0.0588 | +0.0071 | +0.1712 | +0.1955 | +0.0293 | +0.0321 | +0.0089 | +0.0086 | +0.0063 (0.8) |
| s4_2.5B_d | 28 | +0.0470 | +0.0524 | +0.0070 | +0.1488 | +0.1718 | +0.0253 | +0.0276 | +0.0075 | +0.0077 | +0.0050 (0.8) |
| s0_init | 28 | +0.0001 | +0.0001 | -0.0003 | +0.0014 | +0.0017 | -0.0001 | -0.0003 | -0.0001 | -0.0004 | -0.0001 (0.95) |

![K-1 increments](figures/kernel_k1_increments.png)

---

## K-1b. Does a kernel history add beyond the linear running mean?

**Measure:** G(k) = R²([z; m; μφ]) − R²([z; m]).

### Rule (pre-registered)

- **"Kernel history adds":** G(k) ≥ 0.01 for some k ∈ {4, 8, 16} and some layer L ∈ {24, 28}, in all five 2.5B seeds.
  Layer 20 (seed 0) and `s0_10B_d` are reported alongside.
- **Otherwise:** H4's redundancy reading also holds for higher-order history.

### Verdict: no kernel history gain

- G(k) at layers 24 and 28, all five seeds: 0.0019–0.0026 (k = 4), 0.0019–0.0027 (k = 8), 0.0012–0.0019 (k = 16). The
  bar is 0.01.
- Alongside: seed 0 at layer 20, G(4) = 0.0028; `s0_10B_d` at layers 20–28, G ≤ 0.0026.
- **Descriptive:** for the block target, G = 0.0065–0.0090 at layers 24 and 28 and 0.012 at layer 16 (both seed-0
  models). The block target is not covered by the rule; this is the largest kernel-history effect seen.
- The optional cross-model generality runs are not triggered.

---

## K-2. Where and how does generated text depart from human text? (descriptive; extends E7)

**Set-up** (full detail in the prereg):
- **Samples:** E7's test split, 5,000 contexts. Each context contributes its gold block; T4 is `s0_10B_d`'s own first
  valid proposal sample; the held-out generator is `s1_5B_d`'s first sample. OOD gold: E7's OOD split, 2,000 contexts.
- **States:** `s0_10B_d` reads context + block through E7's forward, at layers 4–28. Coordinates: whitened PCA-256 per
  layer, fitted on 30,000 train gold blocks.
- **Parts:** full (every block state); slow (block mean − context mean, one per block); fast (block state − block mean).
- **Measure:** BW² between Gaussian fits = mean term + Bures term.
- **Design:** 2,000 contexts per side, disjoint; the split-half floor is gold vs gold. Point estimates are means over
  20 disjoint draws.
- **Uncertainty (amendment 2, post hoc):** the pre-registered percentile CIs on BW² come from with-replacement
  resampling. Duplicate contexts roughly double every BW² (bootstrap floor ≈ 1.96 × the point floor), so those CIs do
  not bracket the point estimates. They stay in `kernel_checks_metrics.json` (`k2.layers`) for the record. The report
  uses the same 500 draws (checked identical) and takes each replicate's excess over its own floor, where the shared
  bias cancels; the bootstrap excess means sit at or slightly below the point excesses.

### Report (no rule decides anything)

- **Departure layer: none.** In no part and at no layer does BW²(gold, generated) exceed 3 × the floor, for either
  generator. The largest ratios are 1.09 (T4) and 1.13 (held-out), full part, layer 16.
- **Scale reference:** gold test vs gold OOD crosses 3 × the floor at layer 12 (full) and layer 24 (fast), and reaches
  4.8 × (full, layer 24). The slow part never crosses (≤ 1.54 ×). In the full and fast parts, the OOD excess is 13–240 × the generated excess.
- **Is there any excess at all?**
  - **T4 (own samples):** no interval excludes 0. The closest are layer 16, full and fast (5% and 4% of replicates ≤ 0).
  - **Held-out generator:** the excess is above 0 at layer 16 (full +0.06 … +0.41, fast +0.03 … +0.25) and at layer 12
    (fast). These are 3 of 42 generated intervals, clustered at mid-depth where T4 also comes closest.
- **Where it sits: the fast part, as covariance.**
  - Slow part: ratio 1.00–1.02, and every interval includes 0. Block means, relative to their context, look human.
  - Fast part: ratio 1.05–1.09 (T4) and 1.06–1.13 (held-out); the within-block covariance carries the small excess.
  - Full part, mean term's share of the excess (point estimates): 3% at layer 4, 22% at layer 16, 39% at layer 28,
    while the excess itself shrinks after layer 16.
- **Held-out vs own samples:** the held-out generator is further from gold at every layer of the full and fast parts.
  This matches E7, where the energy head separated the held-out generator from gold more easily (two-way 0.706) than
  its own proposal samples (0.651).
- **Reading:**
  - E7's energy heads tell generated from human blocks at 0.65–0.71 two-way accuracy, but the generated blocks' states
    are, as a population, at the gold-vs-gold noise floor in mean and covariance.
  - So E7's signal is not a shift in the first two moments of these states. It is per context (gold vs sample *given the
    same context*, which these marginal comparisons cannot see), or it lies beyond second moments.

### Tables

**Point estimates** (mean over 20 draws; ratio = BW² / split-half floor; mean share = mean term / BW²):

| Layer | part | floor BW² | T4 / floor | held-out / floor | OOD / floor | T4 mean share | held-out mean share |
|---|---|---|---|---|---|---|---|
| 4 | full | 3.899 | 1.05 | 1.06 | 1.83 | 0.01 | 0.01 |
| 4 | slow | 1.582 | 1.01 | 1.01 | 1.21 | 0.02 | 0.02 |
| 4 | fast | 3.466 | 1.05 | 1.06 | 1.65 | 0.00 | 0.00 |
| 8 | full | 2.633 | 1.05 | 1.06 | 2.84 | 0.02 | 0.02 |
| 8 | slow | 1.757 | 1.00 | 1.01 | 1.30 | 0.02 | 0.02 |
| 8 | fast | 2.168 | 1.05 | 1.07 | 2.14 | 0.00 | 0.00 |
| 12 | full | 2.192 | 1.07 | 1.10 | 3.14 | 0.03 | 0.03 |
| 12 | slow | 2.278 | 1.00 | 1.00 | 1.32 | 0.02 | 0.03 |
| 12 | fast | 1.612 | 1.08 | 1.10 | 2.40 | 0.00 | 0.00 |
| 16 | full | 2.1 | 1.09 | 1.13 | 3.55 | 0.04 | 0.05 |
| 16 | slow | 2.691 | 1.01 | 1.02 | 1.38 | 0.03 | 0.04 |
| 16 | fast | 1.3 | 1.09 | 1.13 | 2.66 | 0.00 | 0.00 |
| 20 | full | 2.843 | 1.05 | 1.07 | 3.75 | 0.04 | 0.05 |
| 20 | slow | 3.533 | 1.01 | 1.02 | 1.41 | 0.03 | 0.03 |
| 20 | fast | 1.261 | 1.07 | 1.10 | 2.65 | 0.00 | 0.00 |
| 24 | full | 3.66 | 1.02 | 1.03 | 4.77 | 0.03 | 0.04 |
| 24 | slow | 3.623 | 1.00 | 1.00 | 1.54 | 0.02 | 0.03 |
| 24 | fast | 1.189 | 1.06 | 1.08 | 3.49 | 0.00 | 0.00 |
| 28 | full | 4.12 | 1.01 | 1.02 | 4.60 | 0.03 | 0.03 |
| 28 | slow | 3.674 | 1.00 | 1.00 | 1.53 | 0.02 | 0.02 |
| 28 | fast | 1.186 | 1.05 | 1.07 | 3.64 | 0.00 | 0.00 |

**Excess over the floor** (amendment 2; percentile 95% CI over 500 bootstrap replicates; share = replicates with
excess ≤ 0; OOD ratio CI is the within-replicate ratio, which the shared bias pulls toward 1):

| Layer | part | T4 excess CI | T4 share ≤ 0 | held-out excess CI | held-out share ≤ 0 | OOD ratio CI |
|---|---|---|---|---|---|---|
| 4 | full | [-0.309, +0.582] | 0.24 | [-0.303, +0.570] | 0.29 | [1.32, 1.50] |
| 4 | slow | [-0.155, +0.205] | 0.62 | [-0.151, +0.124] | 0.60 | [1.04, 1.17] |
| 4 | fast | [-0.294, +0.492] | 0.24 | [-0.278, +0.490] | 0.30 | [1.23, 1.40] |
| 8 | full | [-0.159, +0.371] | 0.22 | [-0.153, +0.354] | 0.22 | [1.78, 2.03] |
| 8 | slow | [-0.124, +0.104] | 0.58 | [-0.125, +0.116] | 0.59 | [1.08, 1.19] |
| 8 | fast | [-0.140, +0.303] | 0.22 | [-0.112, +0.292] | 0.21 | [1.47, 1.65] |
| 12 | full | [-0.067, +0.298] | 0.10 | [-0.009, +0.348] | 0.03 | [1.91, 2.17] |
| 12 | slow | [-0.148, +0.095] | 0.63 | [-0.156, +0.106] | 0.63 | [1.09, 1.19] |
| 12 | fast | [-0.033, +0.228] | 0.08 | [+0.008, +0.265] | 0.02 | [1.58, 1.77] |
| 16 | full | [-0.022, +0.319] | 0.05 | [+0.059, +0.408] | 0.00 | [2.11, 2.39] |
| 16 | slow | [-0.136, +0.136] | 0.48 | [-0.122, +0.142] | 0.36 | [1.12, 1.22] |
| 16 | fast | [-0.017, +0.204] | 0.04 | [+0.031, +0.248] | 0.01 | [1.70, 1.91] |
| 20 | full | [-0.106, +0.273] | 0.17 | [-0.020, +0.348] | 0.05 | [2.19, 2.49] |
| 20 | slow | [-0.184, +0.157] | 0.54 | [-0.171, +0.177] | 0.42 | [1.14, 1.23] |
| 20 | fast | [-0.037, +0.162] | 0.12 | [-0.013, +0.179] | 0.05 | [1.69, 1.92] |
| 24 | full | [-0.191, +0.248] | 0.41 | [-0.131, +0.290] | 0.27 | [2.69, 3.05] |
| 24 | slow | [-0.247, +0.138] | 0.72 | [-0.257, +0.120] | 0.72 | [1.19, 1.30] |
| 24 | fast | [-0.071, +0.130] | 0.24 | [-0.057, +0.143] | 0.18 | [2.07, 2.37] |
| 28 | full | [-0.228, +0.249] | 0.43 | [-0.187, +0.276] | 0.38 | [2.58, 2.96] |
| 28 | slow | [-0.251, +0.139] | 0.68 | [-0.278, +0.133] | 0.74 | [1.18, 1.30] |
| 28 | fast | [-0.066, +0.114] | 0.33 | [-0.052, +0.126] | 0.22 | [2.12, 2.44] |

**All generated samples vs all 5,000 gold blocks** (descriptive; no matched floor): in `kernel_checks_metrics.json`
under `k2.layers.<L>.all_samples`.

![K-2 departure](figures/kernel_k2_bw_ratio.png)

## K-3. BW geometry across depth and training (descriptive; optional)

**Set-up:**
- **States:** RMS-normalized residual states h / rms(h), raw 1,024-dimensional basis (every state has norm 32, so BW² is
  on one scale at every layer). `probe_id`, all 2,000 documents, positions t ≥ 1.
- **Depth:** BW² between Gaussian fits of adjacent layers 0 → 1 … 27 → 28, for `s0_2.5B_d` and `s0_10B_d`.
- **Training:** at layers 16, 24 and 28, BW² between seed 0's trunk checkpoints (2.0B / 4.0B / 8.0B tokens, stable
  phase) and between the decayed models (2.5B / 5B / 10B).
- **Floor:** split-half (two fixed halves of the documents) per model and layer.
- **Run:** 6 min on the Spark (depth 2 min, training 4 min).

### Across depth

- **The GatedAttn blocks stand out.** The layout is [GDN, GDN, GDN, GatedAttn] × 7, so the steps into layers 4, 8, …, 28
  pass through an attention block.
  - Every attention step moves the state distribution more than the step after it, in both models (6 of 6 testable).
  - It is also larger than the step before it in 7 of 7 cases for `s0_2.5B_d` and 5 of 7 for `s0_10B_d`.
  - The mean term's share also peaks at most attention steps (2.5B: 0.28, 0.18, 0.15, 0.25, 0.32, 0.41, 0.80).
- **Shape:** a very large first step (the embedding into block 1: BW² ≈ 1,000–1,240), large early steps (layers 1–4),
  a calm middle (steps into layers 13–26: BW² 2.8–11; at layers 21–26 0.9–2.2 × the floor, apart from the
  attention step into layer 24), and a large last step into layer 28, dominated by the mean (share 0.66–0.80).
- **More training, smaller steps:** `s0_10B_d`'s adjacent steps are 1.2–2.3 × smaller than `s0_2.5B_d`'s through the
  middle (into layers 13–26), and its floor is lower. Its steps into layers 25 and 26 are at its floor (3.16 and 3.07
  against 3.02 and 3.31).
- **E1's cross-seed CKA dip (layers 14–20):** no BW² feature marks it. It sits in the calm middle, where the adjacent
  steps are small; the floor (document-to-document spread) starts to rise there (2.5B: 1.3–1.4 up to layer 15, 1.6 at
  layer 16, 2.3 at layer 20, 3.9 at layer 26).

### Across training

- **Training moves the distribution beyond the floor:** 3.7–60 × the larger of the two models' floors, for every
  checkpoint pair.
- **The movement slows:** from 2.0B to 4.0B tokens BW² is 35–67; from 4.0B to 8.0B, twice as many tokens, 14–41.
  The exception is layer 28 on the trunk (35 → 41). The decayed models slow everywhere (2.5B → 5B: 27–68; 5B → 10B:
  9.5–47).
- **Shift vs reshape:**
  - Early training mostly reshapes: the Bures (covariance) term is 57–69% of BW² from 2.0B to 4.0B tokens.
  - Later training shifts more: the mean term is 42–52% from 4.0B to 8.0B (trunk) and 56–67% from 5B to 10B (decayed).
  - At layer 28 the decayed models differ mostly by their mean (65–74%), as the last-layer step across depth does.

### Tables

**Across depth** (BW² from layer l to l + 1; floor at layer l + 1):

| step | block | s0_2.5B_d BW² | s0_2.5B_d mean share | s0_2.5B_d floor (into) | s0_10B_d BW² | s0_10B_d mean share | s0_10B_d floor (into) |
|---|---|---|---|---|---|---|---|
| 0→1 | GDN | 1047.29 | 0.29 | 1.19 | 1242.24 | 0.55 | 1.03 |
| 1→2 | GDN | 60.91 | 0.26 | 1.22 | 26.44 | 0.16 | 1.07 |
| 2→3 | GDN | 27.11 | 0.10 | 1.22 | 20.98 | 0.11 | 1.00 |
| 3→4 | attn | 39.34 | 0.28 | 1.39 | 25.14 | 0.17 | 1.07 |
| 4→5 | GDN | 16.12 | 0.09 | 1.37 | 9.26 | 0.08 | 1.11 |
| 5→6 | GDN | 12.47 | 0.06 | 1.35 | 7.79 | 0.11 | 1.02 |
| 6→7 | GDN | 13.05 | 0.11 | 1.29 | 9.79 | 0.16 | 0.89 |
| 7→8 | attn | 17.53 | 0.18 | 1.38 | 9.59 | 0.13 | 0.98 |
| 8→9 | GDN | 10.24 | 0.13 | 1.28 | 5.22 | 0.14 | 0.90 |
| 9→10 | GDN | 8.09 | 0.05 | 1.25 | 4.07 | 0.09 | 0.84 |
| 10→11 | GDN | 10.89 | 0.07 | 1.25 | 5.48 | 0.13 | 0.79 |
| 11→12 | attn | 13.48 | 0.15 | 1.36 | 6.65 | 0.14 | 0.84 |
| 12→13 | GDN | 5.97 | 0.09 | 1.31 | 3.09 | 0.10 | 0.81 |
| 13→14 | GDN | 7.92 | 0.09 | 1.34 | 3.69 | 0.13 | 0.80 |
| 14→15 | GDN | 8.29 | 0.13 | 1.40 | 4.73 | 0.21 | 0.80 |
| 15→16 | attn | 8.93 | 0.25 | 1.61 | 3.92 | 0.20 | 0.94 |
| 16→17 | GDN | 4.67 | 0.19 | 1.54 | 2.84 | 0.19 | 0.92 |
| 17→18 | GDN | 6.92 | 0.12 | 1.60 | 3.66 | 0.15 | 0.95 |
| 18→19 | GDN | 8.41 | 0.13 | 1.85 | 5.56 | 0.15 | 1.17 |
| 19→20 | attn | 11.41 | 0.32 | 2.31 | 6.50 | 0.26 | 1.54 |
| 20→21 | GDN | 5.35 | 0.15 | 2.56 | 3.96 | 0.15 | 1.83 |
| 21→22 | GDN | 4.04 | 0.14 | 2.79 | 3.32 | 0.17 | 2.12 |
| 22→23 | GDN | 4.41 | 0.11 | 2.90 | 3.43 | 0.17 | 2.12 |
| 23→24 | attn | 11.07 | 0.41 | 3.36 | 6.52 | 0.38 | 2.60 |
| 24→25 | GDN | 5.14 | 0.27 | 3.79 | 3.16 | 0.19 | 3.02 |
| 25→26 | GDN | 6.61 | 0.33 | 3.92 | 3.07 | 0.24 | 3.31 |
| 26→27 | GDN | 24.78 | 0.52 | 3.90 | 4.78 | 0.45 | 3.05 |
| 27→28 | attn | 130.81 | 0.80 | 3.57 | 39.98 | 0.66 | 3.15 |

**Across training:**

| group | layer | pair | BW² | mean term | Bures term | mean share | floors (each model) |
|---|---|---|---|---|---|---|---|
| trunk | 16 | 2.0B_s → 4.0B_s | 66.55 | 20.77 | 45.78 | 0.31 | 2.0B_s 1.75, 4.0B_s 0.97, 8.0B_s 0.87 |
| trunk | 16 | 2.0B_s → 8.0B_s | 104.51 | 37.35 | 67.16 | 0.36 | 2.0B_s 1.75, 4.0B_s 0.97, 8.0B_s 0.87 |
| trunk | 16 | 4.0B_s → 8.0B_s | 17.86 | 9.05 | 8.81 | 0.51 | 2.0B_s 1.75, 4.0B_s 0.97, 8.0B_s 0.87 |
| trunk | 24 | 2.0B_s → 4.0B_s | 35.96 | 11.12 | 24.83 | 0.31 | 2.0B_s 3.31, 4.0B_s 2.36, 8.0B_s 2.29 |
| trunk | 24 | 2.0B_s → 8.0B_s | 56.47 | 17.97 | 38.50 | 0.32 | 2.0B_s 3.31, 4.0B_s 2.36, 8.0B_s 2.29 |
| trunk | 24 | 4.0B_s → 8.0B_s | 13.82 | 5.87 | 7.96 | 0.42 | 2.0B_s 3.31, 4.0B_s 2.36, 8.0B_s 2.29 |
| trunk | 28 | 2.0B_s → 4.0B_s | 35.00 | 14.88 | 20.12 | 0.43 | 2.0B_s 3.11, 4.0B_s 2.55, 8.0B_s 2.59 |
| trunk | 28 | 2.0B_s → 8.0B_s | 107.22 | 55.47 | 51.75 | 0.52 | 2.0B_s 3.11, 4.0B_s 2.55, 8.0B_s 2.59 |
| trunk | 28 | 4.0B_s → 8.0B_s | 40.83 | 21.20 | 19.63 | 0.52 | 2.0B_s 3.11, 4.0B_s 2.55, 8.0B_s 2.59 |
| decayed | 16 | 2.5B_d → 5B_d | 49.10 | 14.50 | 34.60 | 0.30 | 2.5B_d 1.61, 5B_d 0.92, 10B_d 0.94 |
| decayed | 16 | 2.5B_d → 10B_d | 75.52 | 29.86 | 45.66 | 0.40 | 2.5B_d 1.61, 5B_d 0.92, 10B_d 0.94 |
| decayed | 16 | 5B_d → 10B_d | 13.13 | 8.82 | 4.32 | 0.67 | 2.5B_d 1.61, 5B_d 0.92, 10B_d 0.94 |
| decayed | 24 | 2.5B_d → 5B_d | 26.91 | 8.04 | 18.87 | 0.30 | 2.5B_d 3.36, 5B_d 2.47, 10B_d 2.60 |
| decayed | 24 | 2.5B_d → 10B_d | 41.31 | 14.55 | 26.76 | 0.35 | 2.5B_d 3.36, 5B_d 2.47, 10B_d 2.60 |
| decayed | 24 | 5B_d → 10B_d | 9.52 | 5.37 | 4.15 | 0.56 | 2.5B_d 3.36, 5B_d 2.47, 10B_d 2.60 |
| decayed | 28 | 2.5B_d → 5B_d | 67.71 | 48.28 | 19.44 | 0.71 | 2.5B_d 3.57, 5B_d 3.12, 10B_d 3.15 |
| decayed | 28 | 2.5B_d → 10B_d | 180.75 | 133.42 | 47.33 | 0.74 | 2.5B_d 3.57, 5B_d 3.12, 10B_d 3.15 |
| decayed | 28 | 5B_d → 10B_d | 46.90 | 30.32 | 16.58 | 0.65 | 2.5B_d 3.57, 5B_d 3.12, 10B_d 3.15 |

![K-3 depth](figures/kernel_k3_depth.png)

## K-1′. Lookahead in A1's setting, with two nonlinear readouts (Amendment 3)

**Question** (planner §3). The consolidated report will say that lookahead is one token deep, for nonlinear readouts
too. Does that hold in A1's own setting (residual targets, γ chosen on validation)? And does it hold with a second
nonlinear family, since K-1's random-feature readout chose its widest bandwidth and is close to linear?

**Set-up** (Amendment 3; data, positions and coordinates as in K-1):
- **Model-layers (15):** `s0_2.5B_d` and `s0_10B_d` at L20, L24 and L28; seeds 1–4 (2.5B) at L24 and L28; `s0_init`
  at L28.
- **Targets:**
  - A1's residual targets e_{t+k} = z_{t+k} − μ_doc for k ∈ {1, 4, 8};
  - the block target (the mean of the next 16 states minus m_t at γ = 0.95, fixed);
  - shuffled-document versions of each.
- **History:** γ per target, chosen on validation from N7's grid {0.5, 0.8, 0.9, 0.95, 0.98, 0.99}, separately for the
  linear history m (γ_lin) and the kernel history μφ (γ_ker). The MLP uses γ_lin.
- **Readouts:**
  - (i) linear ridge;
  - (ii) RFF at K-1's σ (2 × σ_med), D = 8,192;
  - (iii) MLP on [z_t; m_t]: hidden width 1,024, GELU; AdamW; early stopping on the validation documents; 3 restarts,
    the best on validation reported.
- **Measure:** the state's increment over the history, Δ_F(k) = R²_F(state + history) − R²_F(history alone), on test
  documents.
- **Run:** 15 model-layers in 2.8 Spark-hours: ≈ 11 min each, of which ≈ 9 min RFF and ≈ 2 min MLP.

### Rule (pre-registered)

k = 4 and k = 8; decision layers 20, 24 and 28.
- **"Shallow, confirmed for nonlinear readouts":** for the RFF and the MLP, at every tested model-layer,
  Δ_F(k) ≤ 0.005 **and** Δ_F(k) ≤ 1.5 × Δ_lin(k).
- **"Nonlinear lookahead":** for some family, some k and some layer, Δ_F(k) ≥ 0.005 **and** Δ_F(k) ≥ 3 × Δ_lin(k), in
  every 2.5B seed tested at that layer.
- **Otherwise "inconclusive".**
- **Control:** shuffled targets, full RFF and full MLP readouts, R² < 0.005, or K-1′ stops.
- **Prereg note:** at k = 8 the 1.5 × Δ_lin bound sits at the readouts' noise level. Seed spread and MLP restart
  spread are reported; the verdict is the rule's.

### Verdict: inconclusive — no nonlinear lookahead; the k = 8 ratio bound fails at 5 cells, all of size ≤ 0.0008

- **Controls pass.**
  - Shuffled targets: full-readout R² ≤ −0.0006 (RFF) and ≤ −0.0016 (MLP) at every model-layer.
  - Untrained model: every increment between −0.0010 and +0.0006.
- **"Nonlinear lookahead" fails on the absolute bar, everywhere.** The largest nonlinear increment at k = 4 or 8 is
  0.0022 (the MLP, e_{t+8}, `s0_2.5B_d` L20), under half of 0.005.
- **"Shallow, confirmed" holds at k = 4 in all 14 trained model-layers.**
  - The RFF adds less than the linear readout: Δ_rff(4) = −0.0003 to +0.0011, against Δ_lin(4) = 0.0011–0.0018.
  - The MLP matches it: Δ_mlp(4) ≤ 1.09 × Δ_lin(4).
- **It fails at k = 8, for the RFF only, at 5 cells.** The MLP stays ≤ 1.39 × Δ_lin(8) everywhere.

  | cell | Δ_rff(8) | Δ_lin(8) | bound 1.5 × Δ_lin | γ_lin / γ_ker |
  |---|---|---|---|---|
  | `s0_2.5B_d` L24 | 0.00034 | 0.00020 | 0.00030 | 0.5 / 0.8 |
  | `s2_2.5B_d` L24 | 0.00073 | 0.00019 | 0.00028 | 0.5 / 0.8 |
  | `s3_2.5B_d` L24 | 0.00078 | 0.00018 | 0.00027 | 0.5 / 0.8 |
  | `s4_2.5B_d` L24 | 0.00076 | 0.00022 | 0.00033 | 0.5 / 0.8 |
  | `s0_10B_d` L28 | 0.00059 | 0.00011 | 0.00017 | 0.5 / 0.5 |

### Why the k = 8 bound fails: near-tied γ choices (Amendment 4, post hoc, descriptive)

- **Δ_lin(8) depends steeply on γ.** At every trained model-layer it is 0.0001–0.0003 at γ = 0.5, 0.0012–0.0016 at
  0.8 and 0.007–0.009 at 0.95.
  - The increment at k = 8 mostly measures what a slow history misses about recent tokens.
  - Which γ wins on validation decides whether the bound is ≈ 0.0003 or ≈ 0.002.
- **At k = 8 the γ choice is a near-tie.** The validation R² at γ = 0.5 and γ = 0.8 differ by ≤ 0.0003 for the linear
  history and ≤ 0.0007 for the kernel history.
  - At L24, in all five 2.5B seeds, the two families fell on opposite sides: γ_lin = 0.5, γ_ker = 0.8.
  - So the RFF's increment at γ = 0.8 was held to a bound set by the linear increment at γ = 0.5.
- **At matched γ, four of the five failures disappear.** At L24, Δ_lin(8) at the RFF's γ (0.8) is 0.0015–0.0016. The
  RFF's 0.0003–0.0008 is 0.2–0.5 × of it.
  - The re-run reproduces K-1′'s Δ_lin at γ_lin exactly (largest difference 0.0).
  - It is the same pass, keeping every γ.
- **One cell fails at matched γ:** `s0_10B_d` L28, both γ = 0.5. Δ_rff(8) = 0.00059 against Δ_lin(8) = 0.00011, over
  the bound by 0.0004.
  - For scale, the five-seed SD of Δ_rff(8) at L24 is 0.0002, so this is about two seed SDs. At L28 the 2.5B seeds
    agree within 0.00006, at 0.00084–0.00090, all under their bound.
  - The RFF's increment on shuffled targets is −0.0004 to −0.0006: a negative offset, not a spread.
  - There is no seed band at 10B.
- **MLP restart spread** (test R², range over the three restarts): ≤ 0.0004 at k = 4 and ≤ 0.0002 at k = 8 (medians
  0.0001).

### Reading

- **No nonlinear lookahead, in A1's own setting.**
  - Two nonlinear families find nothing beyond the linear increment at k = 4.
  - At k = 8 every increment is ≤ 0.0022 (MLP) and ≤ 0.0009 (RFF).
  - The claim "lookahead is one token deep, for nonlinear readouts too" now rests on a measurement, not a ratio.
- **The verdict is "inconclusive", by the rule's letter.**
  - The 1.5 × Δ_lin(8) bound fails at five cells (as the prereg warned, at the noise level).
  - Four of them come from comparing families at different, near-tied γ.
  - The fifth is a 0.0006 increment at `s0_10B_d` L28.
- **For future rules:** the matched-γ wording now in the checklist would have compared at one γ. Here it would have
  left one failing cell, 0.0004 over a bound of 0.0002. A ratio bound on an increment that small needs an absolute
  floor (for example, "or ≤ 0.001").
- **Descriptive, beyond the rule:**
  - At k = 1 the RFF adds +0.003–0.004 over linear (0.025–0.029 against 0.021–0.027), as in K-1. The MLP does not:
    0.023–0.025, below the linear value at L20 and L24 and above it at L28.
  - On the block target, the increments are linear 0.047–0.053, RFF 0.052–0.059 and MLP 0.045–0.056.

### Tables

**Increments** (test R²; γ chosen on validation; "shuffled max" is the full readout's R² on shuffled targets):

| Model | Layer | γ_lin (4 / 8) | γ_ker (4 / 8) | Δ_lin(4) | Δ_rff(4) | Δ_mlp(4) | Δ_lin(8) | Δ_rff(8) | Δ_mlp(8) | Δ_lin(1) | Δ_rff(1) | Δ_mlp(1) | block lin / rff / mlp | shuffled max rff / mlp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s0_2.5B_d | 20 | 0.5 / 0.8 | 0.5 / 0.8 | +0.0018 | +0.0011 | +0.0007 | +0.0016 | +0.0002 | +0.0022 | +0.0267 | +0.0294 | +0.0228 | +0.0518 / +0.0562 / +0.0537 | -0.0007 / -0.0019 |
| s0_2.5B_d | 24 | 0.5 / 0.5 | 0.5 / 0.8 | +0.0015 | +0.0006 | +0.0011 | +0.0002 | +0.0003 | -0.0002 | +0.0248 | +0.0286 | +0.0241 | +0.0509 / +0.0562 / +0.0524 | -0.0009 / -0.0022 |
| s0_2.5B_d | 28 | 0.5 / 0.8 | 0.5 / 0.8 | +0.0012 | -0.0000 | +0.0013 | +0.0013 | +0.0009 | +0.0016 | +0.0214 | +0.0249 | +0.0243 | +0.0473 / +0.0526 / +0.0463 | -0.0012 / -0.0025 |
| s0_10B_d | 20 | 0.5 / 0.8 | 0.5 / 0.8 | +0.0016 | +0.0009 | +0.0008 | +0.0016 | +0.0005 | +0.0020 | +0.0260 | +0.0293 | +0.0230 | +0.0528 / +0.0571 / +0.0548 | -0.0006 / -0.0019 |
| s0_10B_d | 24 | 0.5 / 0.5 | 0.5 / 0.5 | +0.0014 | +0.0003 | +0.0011 | +0.0001 | +0.0001 | -0.0003 | +0.0247 | +0.0287 | +0.0242 | +0.0524 / +0.0572 / +0.0537 | -0.0008 / -0.0022 |
| s0_10B_d | 28 | 0.5 / 0.5 | 0.5 / 0.5 | +0.0011 | -0.0003 | +0.0009 | +0.0001 | +0.0006 | -0.0001 | +0.0210 | +0.0250 | +0.0239 | +0.0484 / +0.0530 / +0.0473 | -0.0011 / -0.0024 |
| s1_2.5B_d | 24 | 0.5 / 0.5 | 0.5 / 0.8 | +0.0015 | +0.0007 | +0.0007 | +0.0003 | +0.0003 | -0.0001 | +0.0239 | +0.0277 | +0.0230 | +0.0532 / +0.0585 / +0.0551 | -0.0008 / -0.0021 |
| s1_2.5B_d | 28 | 0.5 / 0.8 | 0.5 / 0.8 | +0.0012 | -0.0000 | +0.0013 | +0.0012 | +0.0009 | +0.0016 | +0.0214 | +0.0250 | +0.0246 | +0.0470 / +0.0525 / +0.0451 | -0.0012 / -0.0025 |
| s2_2.5B_d | 24 | 0.5 / 0.5 | 0.5 / 0.8 | +0.0014 | +0.0005 | +0.0011 | +0.0002 | +0.0007 | -0.0002 | +0.0241 | +0.0277 | +0.0234 | +0.0526 / +0.0576 / +0.0535 | -0.0008 / -0.0021 |
| s2_2.5B_d | 28 | 0.5 / 0.8 | 0.5 / 0.8 | +0.0012 | -0.0001 | +0.0011 | +0.0012 | +0.0009 | +0.0015 | +0.0211 | +0.0247 | +0.0242 | +0.0468 / +0.0521 / +0.0457 | -0.0012 / -0.0025 |
| s3_2.5B_d | 24 | 0.5 / 0.5 | 0.5 / 0.8 | +0.0015 | +0.0004 | +0.0013 | +0.0002 | +0.0008 | -0.0002 | +0.0243 | +0.0279 | +0.0235 | +0.0516 / +0.0565 / +0.0522 | -0.0009 / -0.0023 |
| s3_2.5B_d | 28 | 0.5 / 0.8 | 0.5 / 0.8 | +0.0012 | -0.0000 | +0.0013 | +0.0013 | +0.0009 | +0.0015 | +0.0212 | +0.0248 | +0.0235 | +0.0477 / +0.0531 / +0.0457 | -0.0012 / -0.0025 |
| s4_2.5B_d | 24 | 0.5 / 0.5 | 0.5 / 0.8 | +0.0015 | +0.0005 | +0.0014 | +0.0002 | +0.0008 | -0.0001 | +0.0243 | +0.0281 | +0.0242 | +0.0534 / +0.0588 / +0.0555 | -0.0010 / -0.0023 |
| s4_2.5B_d | 28 | 0.5 / 0.8 | 0.5 / 0.8 | +0.0012 | -0.0001 | +0.0012 | +0.0013 | +0.0008 | +0.0016 | +0.0211 | +0.0247 | +0.0244 | +0.0470 / +0.0524 / +0.0457 | -0.0012 / -0.0025 |
| s0_init | 28 | 0.98 / 0.98 | 0.98 / 0.98 | -0.0000 | -0.0004 | -0.0003 | -0.0001 | -0.0005 | -0.0003 | +0.0005 | +0.0006 | +0.0005 | +0.0001 / +0.0001 / -0.0010 | -0.0009 / -0.0016 |

Absolute test R² of the readouts (history-only / full), residual targets:

| Model | Layer | target | ridge m / [z; m] | RFF μφ / [φ; μφ] | MLP m / [z; m] |
|---|---|---|---|---|---|
| s0_2.5B_d | 20 | res4 | 0.0606 / 0.0623 | 0.0690 / 0.0701 | 0.0742 / 0.0749 |
| s0_2.5B_d | 20 | res8 | 0.0268 / 0.0284 | 0.0300 / 0.0302 | 0.0279 / 0.0301 |
| s0_2.5B_d | 24 | res4 | 0.0583 / 0.0598 | 0.0664 / 0.0669 | 0.0688 / 0.0699 |
| s0_2.5B_d | 24 | res8 | 0.0269 / 0.0271 | 0.0298 / 0.0302 | 0.0294 / 0.0292 |
| s0_2.5B_d | 28 | res4 | 0.0540 / 0.0552 | 0.0608 / 0.0608 | 0.0607 / 0.0620 |
| s0_2.5B_d | 28 | res8 | 0.0249 / 0.0262 | 0.0269 / 0.0278 | 0.0245 / 0.0261 |
| s0_10B_d | 20 | res4 | 0.0621 / 0.0637 | 0.0698 / 0.0707 | 0.0743 / 0.0751 |
| s0_10B_d | 20 | res8 | 0.0272 / 0.0288 | 0.0300 / 0.0305 | 0.0283 / 0.0303 |
| s0_10B_d | 24 | res4 | 0.0589 / 0.0603 | 0.0657 / 0.0659 | 0.0672 / 0.0683 |
| s0_10B_d | 24 | res8 | 0.0269 / 0.0271 | 0.0287 / 0.0288 | 0.0287 / 0.0284 |
| s0_10B_d | 28 | res4 | 0.0543 / 0.0555 | 0.0598 / 0.0595 | 0.0593 / 0.0602 |
| s0_10B_d | 28 | res8 | 0.0250 / 0.0251 | 0.0261 / 0.0267 | 0.0254 / 0.0253 |
| s1_2.5B_d | 24 | res4 | 0.0624 / 0.0640 | 0.0710 / 0.0717 | 0.0746 / 0.0754 |
| s1_2.5B_d | 24 | res8 | 0.0290 / 0.0292 | 0.0321 / 0.0324 | 0.0320 / 0.0319 |
| s1_2.5B_d | 28 | res4 | 0.0539 / 0.0551 | 0.0608 / 0.0607 | 0.0607 / 0.0620 |
| s1_2.5B_d | 28 | res8 | 0.0250 / 0.0262 | 0.0270 / 0.0279 | 0.0246 / 0.0262 |
| s2_2.5B_d | 24 | res4 | 0.0603 / 0.0618 | 0.0679 / 0.0683 | 0.0704 / 0.0715 |
| s2_2.5B_d | 24 | res8 | 0.0276 / 0.0277 | 0.0299 / 0.0306 | 0.0298 / 0.0296 |
| s2_2.5B_d | 28 | res4 | 0.0534 / 0.0546 | 0.0600 / 0.0599 | 0.0599 / 0.0610 |
| s2_2.5B_d | 28 | res8 | 0.0248 / 0.0260 | 0.0267 / 0.0276 | 0.0242 / 0.0257 |
| s3_2.5B_d | 24 | res4 | 0.0586 / 0.0601 | 0.0659 / 0.0664 | 0.0682 / 0.0695 |
| s3_2.5B_d | 24 | res8 | 0.0271 / 0.0273 | 0.0293 / 0.0301 | 0.0289 / 0.0287 |
| s3_2.5B_d | 28 | res4 | 0.0547 / 0.0559 | 0.0616 / 0.0615 | 0.0616 / 0.0628 |
| s3_2.5B_d | 28 | res8 | 0.0251 / 0.0263 | 0.0271 / 0.0280 | 0.0246 / 0.0262 |
| s4_2.5B_d | 24 | res4 | 0.0623 / 0.0638 | 0.0704 / 0.0709 | 0.0732 / 0.0746 |
| s4_2.5B_d | 24 | res8 | 0.0287 / 0.0289 | 0.0312 / 0.0319 | 0.0310 / 0.0309 |
| s4_2.5B_d | 28 | res4 | 0.0544 / 0.0556 | 0.0612 / 0.0612 | 0.0613 / 0.0624 |
| s4_2.5B_d | 28 | res8 | 0.0252 / 0.0264 | 0.0273 / 0.0281 | 0.0247 / 0.0263 |
| s0_init | 28 | res4 | 0.0001 / 0.0001 | -0.0002 / -0.0006 | -0.0013 / -0.0015 |
| s0_init | 28 | res8 | 0.0001 / -0.0000 | -0.0002 / -0.0007 | -0.0012 / -0.0016 |

**Amendment 4: the linear increment at every γ** (each nonlinear increment beside Δ_lin at the same γ: the RFF at γ_ker,
the MLP at γ_lin):

| Model | Layer | target | γ_lin / γ_ker | Δ_lin at γ_lin | Δ_lin at γ_ker | Δ_rff (at γ_ker) | Δ_mlp (at γ_lin) | Δ_lin at γ = 0.5 / 0.8 / 0.9 / 0.95 |
|---|---|---|---|---|---|---|---|---|
| s0_10B_d | 20 | res4 | 0.5 / 0.5 | +0.00162 | +0.00162 | +0.00089 | +0.00083 | +0.00162 / +0.00886 / +0.01813 / +0.02908 |
| s0_10B_d | 20 | res8 | 0.8 / 0.8 | +0.00161 | +0.00161 | +0.00046 | +0.00200 | +0.00023 / +0.00161 / +0.00425 / +0.00825 |
| s0_10B_d | 24 | res4 | 0.5 / 0.5 | +0.00138 | +0.00138 | +0.00026 | +0.00112 | +0.00138 / +0.00823 / +0.01742 / +0.02849 |
| s0_10B_d | 24 | res8 | 0.5 / 0.5 | +0.00013 | +0.00013 | +0.00010 | -0.00032 | +0.00013 / +0.00148 / +0.00422 / +0.00847 |
| s0_10B_d | 28 | res4 | 0.5 / 0.5 | +0.00115 | +0.00115 | -0.00028 | +0.00092 | +0.00115 / +0.00732 / +0.01587 / +0.02616 |
| s0_10B_d | 28 | res8 | 0.5 / 0.5 | +0.00011 | +0.00011 | +0.00059 | -0.00013 | +0.00011 / +0.00130 / +0.00384 / +0.00776 |
| s0_2.5B_d | 20 | res4 | 0.5 / 0.5 | +0.00175 | +0.00175 | +0.00107 | +0.00070 | +0.00175 / +0.00861 / +0.01737 / +0.02776 |
| s0_2.5B_d | 20 | res8 | 0.8 / 0.8 | +0.00159 | +0.00159 | +0.00016 | +0.00221 | +0.00027 / +0.00159 / +0.00409 / +0.00790 |
| s0_2.5B_d | 24 | res4 | 0.5 / 0.5 | +0.00149 | +0.00149 | +0.00055 | +0.00111 | +0.00149 / +0.00793 / +0.01665 / +0.02712 |
| s0_2.5B_d | 24 | res8 | 0.5 / 0.8 | +0.00020 | +0.00146 | +0.00034 | -0.00019 | +0.00020 / +0.00146 / +0.00407 / +0.00809 |
| s0_2.5B_d | 28 | res4 | 0.5 / 0.5 | +0.00123 | +0.00123 | -0.00003 | +0.00131 | +0.00123 / +0.00717 / +0.01542 / +0.02532 |
| s0_2.5B_d | 28 | res8 | 0.8 / 0.8 | +0.00126 | +0.00126 | +0.00090 | +0.00157 | +0.00016 / +0.00126 / +0.00369 / +0.00745 |
| s0_init | 28 | res4 | 0.98 / 0.98 | -0.00004 | -0.00004 | -0.00039 | -0.00026 | -0.00007 / -0.00007 / -0.00006 / -0.00005 |
| s0_init | 28 | res8 | 0.98 / 0.98 | -0.00010 | -0.00010 | -0.00048 | -0.00034 | -0.00009 / -0.00009 / -0.00010 / -0.00010 |
| s1_2.5B_d | 24 | res4 | 0.5 / 0.5 | +0.00154 | +0.00154 | +0.00066 | +0.00072 | +0.00154 / +0.00831 / +0.01758 / +0.02872 |
| s1_2.5B_d | 24 | res8 | 0.5 / 0.8 | +0.00025 | +0.00163 | +0.00032 | -0.00009 | +0.00025 / +0.00163 / +0.00446 / +0.00877 |
| s1_2.5B_d | 28 | res4 | 0.5 / 0.5 | +0.00120 | +0.00120 | -0.00004 | +0.00131 | +0.00120 / +0.00705 / +0.01522 / +0.02506 |
| s1_2.5B_d | 28 | res8 | 0.8 / 0.8 | +0.00125 | +0.00125 | +0.00086 | +0.00157 | +0.00017 / +0.00125 / +0.00367 / +0.00742 |
| s2_2.5B_d | 24 | res4 | 0.5 / 0.5 | +0.00144 | +0.00144 | +0.00047 | +0.00107 | +0.00144 / +0.00823 / +0.01738 / +0.02838 |
| s2_2.5B_d | 24 | res8 | 0.5 / 0.8 | +0.00019 | +0.00155 | +0.00073 | -0.00019 | +0.00019 / +0.00155 / +0.00430 / +0.00851 |
| s2_2.5B_d | 28 | res4 | 0.5 / 0.5 | +0.00117 | +0.00117 | -0.00014 | +0.00106 | +0.00117 / +0.00693 / +0.01502 / +0.02480 |
| s2_2.5B_d | 28 | res8 | 0.8 / 0.8 | +0.00122 | +0.00122 | +0.00089 | +0.00154 | +0.00013 / +0.00122 / +0.00362 / +0.00735 |
| s3_2.5B_d | 24 | res4 | 0.5 / 0.5 | +0.00146 | +0.00146 | +0.00041 | +0.00131 | +0.00146 / +0.00800 / +0.01680 / +0.02748 |
| s3_2.5B_d | 24 | res8 | 0.5 / 0.8 | +0.00018 | +0.00148 | +0.00078 | -0.00020 | +0.00018 / +0.00148 / +0.00412 / +0.00824 |
| s3_2.5B_d | 28 | res4 | 0.5 / 0.5 | +0.00123 | +0.00123 | -0.00004 | +0.00126 | +0.00123 / +0.00730 / +0.01570 / +0.02577 |
| s3_2.5B_d | 28 | res8 | 0.8 / 0.8 | +0.00129 | +0.00129 | +0.00087 | +0.00154 | +0.00015 / +0.00129 / +0.00377 / +0.00759 |
| s4_2.5B_d | 24 | res4 | 0.5 / 0.5 | +0.00152 | +0.00152 | +0.00055 | +0.00136 | +0.00152 / +0.00849 / +0.01795 / +0.02934 |
| s4_2.5B_d | 24 | res8 | 0.5 / 0.8 | +0.00022 | +0.00164 | +0.00076 | -0.00008 | +0.00022 / +0.00164 / +0.00451 / +0.00891 |
| s4_2.5B_d | 28 | res4 | 0.5 / 0.5 | +0.00120 | +0.00120 | -0.00005 | +0.00119 | +0.00120 / +0.00711 / +0.01536 / +0.02527 |
| s4_2.5B_d | 28 | res8 | 0.8 / 0.8 | +0.00127 | +0.00127 | +0.00084 | +0.00163 | +0.00016 / +0.00127 / +0.00372 / +0.00748 |

![K-1′ increments](figures/kernel_k1p_increments.png)

## K-3 fingerprints: depth profiles of the intervention exports (Amendment 3; descriptive)

**Question** (planner §4). Did an intervention change *where* the state distribution moves across depth? And (4a) is
the large, mean-dominated final step the block carrying the unigram prior for the linear head?

**Set-up:**
- **Profile:** K-3's depth profile, unchanged: adjacent-layer BW² with its mean and Bures terms and the split-half floor.
- **Added:** the mean direction's share of the state norm at each layer, √(1 − tr Σ / 1,024) = |μ| / √E|h|².
  RMS-normalized states have |h|² = 1,024. This is analogous to S-e's measure, not identical with it.
- **1B tokens (stable phase, step 954, one seed each):** S1 (`hs_s1_1.0B_s`, trainable output bias initialized to log
  unigram frequency) and S2 (`hs_s2_1.0B_s`, mimetic attention init), against seed 0 (`s0_1.0B_s`).
  - No seed band exists at 1B, so differences are read against the baseline's split-half floor.
- **2.5B tokens (decayed):** H4 (`a1_h4_2.5B_d`, context register into layer 15) and H6 (`a2_h6_2.5B_d`, two
  protected slow heads per DeltaNet layer), against the five-seed band (`s0_2.5B_d` … `s4_2.5B_d`, [min, max]).
  - With five seeds, a sixth exchangeable model falls outside [min, max] one time in three per measure. That is
    ≈ 19 of 56 step-measures by chance, so isolated exceedances are not read.
- **Run:** 10 min on the Spark for nine models.

### 4a. Does S1's final step shrink, and its mean share fall? No.

| Model (1B tokens, step 954) | final step 27 → 28: BW² | mean term | Bures term | mean share | ÷ median middle step (13–26) | mean-direction norm share L27 / L28 |
|---|---|---|---|---|---|---|
| seed 0 | 22.49 | 10.23 | 12.26 | 0.45 | 1.8 | 0.611 / 0.666 |
| S1 (output bias) | **122.34** | 62.79 | 59.55 | 0.51 | **9.2** | 0.476 / 0.622 |
| S2 (mimetic init) | 25.53 | 12.97 | 12.56 | 0.51 | 1.8 | 0.595 / 0.669 |

- **S1's final step is 5.4 × seed 0's** (+99.9, or 24 × the floor at layer 28).
  - Both terms grow (mean × 6.1, Bures × 4.9), so its mean share does not fall (0.51 against 0.45).
  - Relative to its own middle steps it is 9.2 × the median, against seed 0's 1.8 ×.
  - S2's final step matches seed 0's (25.5, share 0.51).
- **The mean direction carries less of the state before the last block in S1** (0.48 of the norm at layer 27, against
  0.61), and the last block restores most of it (0.62 at layer 28, against 0.67).
- **The prior did leave S1's final state.** The head-start screen measured S1's mean state logits against log p0 at
  slope 0.022, against seed 0's 1.022 (`reports/headstart/notes.md`). S-e's own mean-direction share fell from 0.661
  to 0.571 there. That measure is taken after the final norm, so it is close to ours but not identical.
- **Record (planner's answers 2026-12-08 noon §A3):** the hypothesis that the large, mean-dominated final step is
  mostly the last block carrying the unigram prior is falsified at 1B (one seed, stable phase). What the step is stays
  open.
- **Reading:** S1's final state no longer encodes the prior, yet its last block's step is larger, not smaller. Its
  mean term grew too. So the large, mean-dominated final step is not mainly the block carrying the unigram prior for
  the linear head. Whatever the last block moves along the mean in S1, it is not the prior.
- **Limits:**
  - One seed, at 1B tokens in the stable phase.
  - At this point seed 0's own final step is small: 1.8 × its middle steps, mean share 0.45. That is far from the
    2.5B decayed models' 19–32 × and 0.79–0.82. So the phenomenon 4a asks about is only weakly present in the
    baseline it is tested against.
- **S1 changes the whole profile, not only the end:**
  - the embedding step is larger (0 → 1: +48 × floor);
  - 9 of the 10 early steps from 1 → 2 to 10 → 11 are smaller, by 2.3–20 × floor;
  - the final step is larger.

### 4b. Each intervention against its baseline

- **H4 and H6 at the final step:** inside the seed band. BW² 137.1 and 144.4 (band 130.8–174.1); mean share 0.80 and
  0.81 (band 0.79–0.82).
- **Exceedances:** H4 14 of 56 step-measures, H6 17 of 56. Both are at the level expected by chance (≈ 19), so only
  structured runs are read.
- **H4: the register's entry step.** The step into layer 15, where the register writes, is the only step where H4's
  BW² is above the band, and its mean share is above the band there too: BW² 9.02 (band 5.90–8.29), mean share 0.159 (band 0.116–0.143). Several later steps
  are slightly smaller than the band (BW² at 19 → 20, 21 → 22, 22 → 23 and 24 → 25).
  - *Correction (2026-12-08 12:00):* H6 is also just above the band in BW² at 14 → 15 (8.48), so the BW² excess at
    this step is shared by both arms, though larger in H4. What is H4's own there is the mean share (H6: 0.120, inside
    the band). The full step table is in `reports/planner_report_2026-12-08.md`, Table T5.
- **H6: the first DeltaNet blocks.**
  - Step 1 → 2 is above the band in both measures: BW² 72.7 (band 33.3–60.9), mean share 0.34 (band 0.07–0.26).
  - Step 2 → 3 is above the band in BW² (28.2 against 16.9–27.1).
  - This fits a change made in every DeltaNet layer that shows most where the state is still being built.
  - H6's mean share is also below the band at all 8 steps from 18 → 19 to 25 → 26.
- **Common to both arms:** the mean share is below the band at 5 of the 6 steps from 17 → 18 to 22 → 23, in both H4
  and H6. A pattern both arms share is not evidence about either intervention.
- **S2 (1B):** differs from seed 0 mainly in the first two steps (0 → 1: −23 × floor; 1 → 2: −16 × floor). It stays
  within 3.3 × floor after that, with a matching final step.
- **As a standard fingerprint:** `python -m tcelm.analysis.kernel_checks k3m <models>` takes ≈ 1 min per model. It
  gives the profile, the floors and the norm share. Future architecture arms, the D0–D3 decoders included, can be read
  against the five-seed band at 2.5B.

### Tables

| Model | final step BW² | mean term | Bures term | mean share | ÷ median middle step | mean-direction norm share (L28) |
|---|---|---|---|---|---|---|
| s0_1.0B_s | 22.49 | 10.23 | 12.26 | 0.45 | 1.8 | 0.666 |
| hs_s1_1.0B_s | 122.34 | 62.79 | 59.55 | 0.51 | 9.2 | 0.622 |
| hs_s2_1.0B_s | 25.53 | 12.97 | 12.56 | 0.51 | 1.8 | 0.669 |
| s0_2.5B_d | 130.81 | 104.52 | 26.29 | 0.80 | 19.3 | 0.753 |
| s1_2.5B_d | 135.91 | 109.36 | 26.55 | 0.80 | 23.7 | 0.783 |
| s2_2.5B_d | 174.08 | 140.17 | 33.92 | 0.81 | 26.3 | 0.776 |
| s3_2.5B_d | 147.31 | 116.80 | 30.51 | 0.79 | 28.7 | 0.798 |
| s4_2.5B_d | 150.98 | 123.45 | 27.53 | 0.82 | 31.7 | 0.776 |
| a1_h4_2.5B_d | 137.13 | 109.18 | 27.95 | 0.80 | 24.2 | 0.780 |
| a2_h6_2.5B_d | 144.39 | 116.48 | 27.91 | 0.81 | 24.3 | 0.785 |
| s0_10B_d | 39.98 | 26.47 | 13.51 | 0.66 | 10.9 | 0.851 |

The every-step lists (2.5B arms outside the seed band; 1B arms beyond the baseline's floor) are in
`reports/kernel_checks_metrics.json` under `k3_fingerprints`.

![K-3 fingerprints](figures/kernel_k3_fingerprints.png)

## K-3 follow-ups F1 and F2 (planner's answers 2026-12-08 noon; descriptive)

- **Run:** `k3m` on the Spark, 15:35–15:41, ≈ 70 s per model. The states and measures are the same as for the
  fingerprints above. "Middle steps" are 12 → 13 to 25 → 26, as in the tables above.
- **Every-step lists:** `reports/kernel_checks_followups.json`.

### F1. Does the decay make the large final step? Mostly, yes.

| Model | final step 27 → 28: BW² | mean term | Bures term | mean share | ÷ median middle step | norm share L28 |
|---|---|---|---|---|---|---|
| s0_1.0B_s (stable) | 22.49 | 10.23 | 12.26 | 0.45 | 1.8 | 0.666 |
| s0_2.0B_s (stable; the 2.5B branch's start) | 40.16 | 22.49 | 17.68 | 0.56 | 6.1 | 0.777 |
| s0_2.5B_d (decayed) | 130.81 | 104.52 | 26.29 | 0.80 | 19.3 | 0.753 |
| s0_8.0B_s (stable; the 10B decay's start) | 18.73 | 10.99 | 7.75 | 0.59 | 5.9 | 0.873 |
| s0_10B_d (decayed) | 39.98 | 26.47 | 13.51 | 0.66 | 10.9 | 0.851 |

- **2.0B trunk → 2.5B decayed:**
  - the final step grows 3.3 × (+29 × the trunk's floor at layer 28);
  - its mean term grows 4.6 × and its Bures term 1.5 ×, so the mean share rises from 0.56 to 0.80.
- **8.0B → 10B:** the final step grows 2.1 × (+8.2 × floor); the mean term 2.4 ×, the mean share 0.59 → 0.66.
- **The rest of the profile barely moves.** Only the embedding step 0 → 1 also changes by more than 5 floors (+21 at
  2.5B, −8 at 10B). The other 26 steps stay within 5.
- **Mean-direction norm share at layer 28 falls in both decays** (0.777 → 0.753, 0.873 → 0.851). At 2.5B the earlier
  layers rise (layer 8: 0.727 → 0.766). At 10B layers 0–27 move by at most 0.013.
- **Reading:**
  - In the stable phase the final step is already several times the middle ones (6 × at 2B and 8B, 1.8 × at 1B).
  - The decay then multiplies it by 2–3, mostly through its mean term.
  - So the five-seed band describes decayed models. A stable-phase export should be read against a stable-phase
    reference, not against the band.
- **Limits:** seed 0 only, two trunk/decay pairs.

### F2. The 17 → 23 dip shared by H4 and H6

- **Provenance** (trunks and decay branches; each run's resolved config and environment record):
  - **The same for all nine 2.5B models** (five seeds, four arms):
    - the machine (`tcelm-a`) and container; torch 2.14.0, fla 0.6.0, no flash-attn package;
    - one GPU, 8 sequences × 32 accumulation steps;
    - the data order: the same step-0 and branch-start batch hashes. Seed 0's records predate the hashes; its data
      manifest hash matches.
    - precision, optimizer and schedule settings: no config difference outside the interventions.
  - **Init seed:** 0 for the four arms, as for seed 0; seeds 1–4 use 1–4.
  - **Parameters beyond the shared backbone:**
    - H4's register (+0.79M);
    - the auxiliary heads of H3c (1.6M) and H1 (6.8M);
    - none for H6.
  - **Commits:** the seeds ran at 9f9e826, e8eb317 and a5524c0 (Dec 1–2). The arms ran later (Dec 4–5), from dirty
    trees except H1:

    | Arm | trunk | decay branch |
    |---|---|---|
    | H4 | 6c570c6 (dirty) | 860f98e (dirty) |
    | H6 | 860f98e (dirty) | 860f98e (dirty) |
    | E2 H3c (R2-A with the dose controller) | 6c570c6 (dirty) | 6c570c6 (dirty) |
    | E2 H1 (`r3_main_lref`) | f7c355b (clean) | 85d2611 (clean) |

  - **Code between the seeds and the arms:** from a5524c0 to each arm's commits, `model/`, `train/` and `data/` only gain
    lines, apart from two checkpoint-saving calls in the trainer.
  - **Not known:** what the dirty trees held, and whether the interventions-off path reproduces the baseline at these
    commits (not re-tested here).
- **Two E2 arms against the five-seed band:**

  | Arm | step-measures outside [min, max] (of 56; ≈ 19 by chance) | mean share below the band, 17 → 18 to 22 → 23 (of 6) | norm-share layers outside (of 29) |
  |---|---|---|---|
  | H4 | 14 | 5 | 0 |
  | H6 | 17 | 5 | 0 |
  | E2 H3c | 18 | 4 | **15** |
  | E2 H1 | 17 | **0** | 2 |

- **The dip is not specific to H4 and H6.**
  - E2 H3c shows it at 4 of the 6 steps. E2 H1 does not show it at any.
  - Neither the init seed nor the host explains it: seed 0 has the same init seed and does not dip, and every model ran
    on the same host.
  - **The three arms that dip ran from dirty trees; H1, which does not, from clean ones.**
    - With four arms this may be chance.
    - What the trees held is not recorded.
  - **Under the planner's §A4 reading,** the dip is not in every non-seed run and no procedural difference is found.
    So it is recorded as shared and unexplained, and left.
- **Also shared:**
  - The mean share at 2 → 3 is below the band in all four arms.
  - At 1 → 2 it is above the band in H6, H3c and H1.
- **E2 H3c's own departure:**
  - Its mean-direction norm share is above the band at 15 of 29 layers (layers 2–11, 17–19 and 23; layer 8: 0.836
    against 0.744–0.804). H4 and H6 have none above.
  - Its final step is inside the band (150.8; mean share 0.82).
- **E2 H1's own departure: the large final step is split over the last two layers.** It is the only arm that reshapes
  the last two layers.
  - 26 → 27 is 71.1 (band 12.5–24.8) and 27 → 28 is 61.6 (band 130.8–174.1).
  - Their sum, 132.7, is below the band's (155.6–186.6).
  - 23 → 24 is also above the band (24.7, band 8.4–16.9).

## Cost

- **K-1:** ≈ 2.8 Spark-hours for 19 model-layers (42–44 min for each 5-layer seed-0 run, 17–18 min for each 2-layer
  seed run, about 10 min for `s0_init`).
- **K-2:** 37 min (18 min of it recomputing E7's states), plus 18 min for amendment 2's bootstrap.
- **K-1 + K-2 ≈ 3.7 Spark-hours,** under the 6-hour line.
- **K-3:** 6 min.
- **K-1′:** 2.8 Spark-hours for 15 model-layers (≈ 11 min each), plus 1 min for Amendment 4's linear re-run.
- **K-3 fingerprints:** 10 min for nine models.
- **F1 / F2:** 5 min for four models.
- **All kernel checks:** ≈ 6.8 Spark-hours, each run when the Spark was otherwise idle.
