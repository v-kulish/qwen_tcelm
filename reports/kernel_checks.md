# Kernel checks: K-1, K-1b, K-2, K-3

- **Task:** the planner's `TASK_kernel_checks_2026-12-07.md`.
- **Preregistration:** `docs/prereg/kernel_checks.md`, with Amendment 1 (per-block feature scaling; the RFF test),
  both committed before any analysis output.
- **Code:** `src/tcelm/analysis/kernel.py`, `src/tcelm/analysis/kernel_checks.py`, `scripts/kernel_checks_report.py`;
  CPU tests `tests/test_kernel.py` (11 pass).
- **Outputs:** `reports/kernel_checks_metrics.json`, `reports/figures/kernel_*.png`. Raw stage outputs stay in
  `analysis_cache/kernel/` (not in git).
- **Machine:** the Spark, through the shared queue, below the swe Stage-1 jobs.

| Item | Rule | Verdict |
|---|---|---|
| K-1 | pre-registered readout rules, decision layers 20 / 24 / 28 | **inconclusive** (no nonlinear lookahead) |
| K-1b | G(k) ≥ 0.01 for some k ≥ 4 at L24 or L28, in all five seeds | **no kernel history gain** |
| K-2 | descriptive | queued (runs next) |
| K-3 | descriptive, optional | not run |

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

## K-2. Where and how does generated text depart from human text?

Queued on the Spark after K-1. This section follows with its note.

## K-3. BW geometry across depth and training

Not run. Optional; only if K-1 and K-2 are done and the Spark is idle.

## Cost

- **K-1:** ≈ 2.8 Spark-hours for 19 model-layers (42–44 min for each 5-layer seed-0 run, 17–18 min for each 2-layer
  seed run, about 10 min for `s0_init`).
- **K-2:** estimated ≈ 0.5 h. **K-1 + K-2 ≈ 3.3 h,** under the 6-hour line.
