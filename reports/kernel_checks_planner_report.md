# Kernel checks K-1, K-1b, K-2, K-3: full report for the planning agent (2026-12-08)

**Task:** `TASK_kernel_checks_2026-12-07.md` (planner).
**Status:** all four items are done, on the Spark only, in ≈ 3.75 Spark-hours.
**Supersedes** the two short notes (`reports/kernel_checks_k1_note.md`, `reports/kernel_checks_k2_note.md`). It adds
K-3, the methods, every deviation and the decisions in one place.

**Documents:**
- Preregistration: `docs/prereg/kernel_checks.md`, with Amendments 1 and 2.
- Section-by-section record with full tables: `reports/kernel_checks.md`.
- Metrics: `reports/kernel_checks_metrics.json`.
- Figures: `reports/figures/kernel_k1_increments.png`, `kernel_k2_bw_ratio.png`, `kernel_k3_depth.png`.

---

## 1. Bottom line

| Item | Rule | Outcome |
|---|---|---|
| **K-1** | pre-registered | **"inconclusive" — no nonlinear lookahead.** The kernel readout tracks the linear one: Δ_ker(4) / Δ_lin(4) = 1.11–1.14 at every decision layer and seed (the rule needs ≥ 3). "Shallow, confirmed" fails only because the *linear* increment at the task's γ = 0.95 is already above the 0.005 bound. |
| **K-1b** | pre-registered | **No kernel history gain.** G(k ≥ 4) = 0.0012–0.0027 at L24 and L28 in all five seeds (bar 0.01). H4's redundancy reading extends to higher-order history. |
| **K-2** | descriptive | **No departure layer.** As a population, generated blocks sit at the human-vs-human noise floor (1.00–1.13 × the floor) in the mean and covariance of `s0_10B_d`'s states, at every depth and in every part. Real OOD shift reaches 4.8 ×. |
| **K-3** | descriptive | **The GatedAttn blocks move the state distribution most** (each attention step exceeds the GDN step after it). Training moves states 3.7–60 × the floor; early training mostly reshapes the covariance, later training increasingly shifts the mean. |

**What this means for the program:**
- **E2's closure stands.** No readout in the tested family finds lookahead at k ≥ 4 that the linear readout misses. There
  is no case for reopening E2 with a nonlinear head.
- **No kernel register.** The backlog entry the K-1b rule would have triggered is not created, and the optional
  cross-model runs (SmolLM2-360M, Qwen3.5-0.8B) are not triggered.
- **E7's machine-vs-human signal is not a population-level shift in state moments.** It is per context (gold vs sample
  given the same context, which marginal comparisons cannot see), or it lies beyond second moments.
- **Two procedural findings,** both handled within the prereg:
  - **The γ mismatch** (K-1): this is why the outcome is "inconclusive" rather than "shallow, confirmed". It is
    explained in §3.3.
  - **A biased bootstrap** (K-2), fixed post hoc by Amendment 2 (§4.2).

## 2. Decisions for you

1. **Optional post-hoc K-1 run in A1's setting** (descriptive, ≈ 1.5 Spark-hours, not queued). It would repeat the
   decision measures with residual targets and γ chosen on N7's grid for both m and μφ, at the decision layers.
   - **What it adds:** whether Δ_ker(4) also stays near A1's ≤ 0.002 when the history summary is fast. That is the
     direct analogue of the "shallow, confirmed" statement in A1's own terms.
   - **Recommendation:** run it only if you want that statement formally closed for nonlinear readouts. The substantive
     answer (kernel ≈ linear from k = 4 on) is already clear.
2. **Future rule wording** (no action now): state bounds like "≤ 0.005" *relative to the linear baseline at matched γ
   and target*. At γ = 0.95 with raw targets, the linear baseline alone was 4–5 × the bound.
3. **E8 input** (your call): a population-level moment-matching or BW objective on block states would have almost
   nothing to correct. A distribution-level regularizer aimed at E7's signal would have to be conditional on the context.

Nothing else is pending. The Spark is idle for the kernel checks.

---

## 3. K-1 and K-1b: is "lookahead is one token deep" a linear-probe limit?

### 3.1 Design (as run)

- **Models and layers:**
  - `s0_2.5B_d` and `s0_10B_d` at layers 12, 16, 20, 24 and 28;
  - seeds 1–4 (2.5B, decayed) at layers 24 and 28;
  - `s0_init` at layer 28;
  - 19 model-layers in total.
- **Data:** `probe_id`, 2,000 documents × 512 tokens, E1's split (train 1,200 / val 300 / test 500 documents).
  - Positions 32 ≤ t ≤ 495, so every target up to t + 16 exists at every position.
  - That gives ≈ 557,000 train rows per model-layer.
- **Coordinates:**
  - whitened PCA-256 (E1's R4 recipe), refitted per model and layer on train documents only (positions t ≥ 1);
  - the linear baselines are recomputed in these coordinates, so linear and kernel numbers compare directly.
- **Kernel features:**
  - random Fourier features for the RBF kernel, fixed draw (seed 20261207);
  - bandwidth σ ∈ {0.5, 1, 2} × σ_med, where σ_med is the median pairwise distance on 20,000 train tokens;
  - σ chosen per model and layer by the mean validation R² of [φ(z); μφ] over the five raw targets.
- **History:** causal EMA, reset at each document start, γ = 0.95 (the task's value): m_t = EMA(z), μφ_t = EMA(φ(z)).
- **Readout:** ridge with intercept, from sufficient statistics (fp32 chunk products accumulated in fp64; fp64
  Cholesky).
  - λ = λ_rel × train rows, λ_rel ∈ {1e-6 … 1}, chosen on validation per feature set and target.
  - Each feature block is scaled to unit mean column variance (Amendment 1).
  - Test R² is variance-weighted over the 256 dimensions.
- **Targets:**
  - raw z_{t+k}, k ∈ {1, 2, 4, 8, 16} (used by the rules);
  - R2-A's block target, mean(z_{t+1…t+16}) − m_t;
  - A1's residual target, e_{t+k} = z_{t+k} − document mean (descriptive).
- **Controls:**
  - shuffled target: a fixed derangement of documents within each split; kernel R² must be < 0.005;
  - the untrained model.

**CPU tests (12 pass),** in `tests/test_kernel.py`:
- moment ridge vs direct (1e-9);
- the RFF ridge equals the dual-form kernel ridge (1e-6);
- RFF converges to the exact RBF kernel ridge at D = 65,536 (within 0.01 R²);
- EMA vs a naive loop;
- the derangement;
- Bures closed forms (identical, commuting and non-commuting 2-D cases);
- K-1 targets, K-2 parts and samples, K-2 excess statistics.

### 3.2 Results at the decision layers

Test R² increments; D = 8,192; σ = 2 × σ_med at every row.

| Model | L | Δ_lin(4) | Δ_ker(4) | ratio | Δ_lin(8) | Δ_ker(8) | Δ_ker(16) | G(4) | G(8) | G(16) |
|---|---|---|---|---|---|---|---|---|---|---|
| s0_2.5B_d | 20 | 0.0250 | 0.0281 | 1.12 | 0.0073 | 0.0068 | 0.0009 | 0.0028 | 0.0027 | 0.0019 |
| s0_2.5B_d | 24 | 0.0226 | 0.0256 | 1.13 | 0.0068 | 0.0066 | 0.0010 | 0.0025 | 0.0026 | 0.0019 |
| s0_2.5B_d | 28 | 0.0201 | 0.0230 | 1.14 | 0.0060 | 0.0056 | 0.0012 | 0.0020 | 0.0021 | 0.0014 |
| s0_10B_d | 20 | 0.0258 | 0.0288 | 1.12 | 0.0074 | 0.0070 | 0.0009 | 0.0026 | 0.0026 | 0.0019 |
| s0_10B_d | 24 | 0.0230 | 0.0258 | 1.12 | 0.0068 | 0.0065 | 0.0015 | 0.0017 | 0.0018 | 0.0012 |
| s0_10B_d | 28 | 0.0203 | 0.0227 | 1.12 | 0.0060 | 0.0056 | 0.0016 | 0.0013 | 0.0014 | 0.0008 |
| s1_2.5B_d | 24 / 28 | 0.0241 / 0.0200 | 0.0274 / 0.0228 | 1.14 / 1.14 | 0.0075 / 0.0059 | 0.0073 / 0.0056 | 0.0012 / 0.0011 | 0.0026 / 0.0020 | 0.0027 / 0.0021 | 0.0019 / 0.0015 |
| s2_2.5B_d | 24 / 28 | 0.0237 / 0.0197 | 0.0267 / 0.0224 | 1.13 / 1.14 | 0.0072 / 0.0059 | 0.0069 / 0.0055 | 0.0015 / 0.0013 | 0.0021 / 0.0019 | 0.0021 / 0.0020 | 0.0014 / 0.0012 |
| s3_2.5B_d | 24 / 28 | 0.0226 / 0.0205 | 0.0256 / 0.0233 | 1.13 / 1.14 | 0.0069 / 0.0061 | 0.0066 / 0.0057 | 0.0015 / 0.0012 | 0.0020 / 0.0019 | 0.0019 / 0.0020 | 0.0013 / 0.0014 |
| s4_2.5B_d | 24 / 28 | 0.0241 / 0.0201 | 0.0274 / 0.0229 | 1.14 / 1.14 | 0.0074 / 0.0060 | 0.0072 / 0.0056 | 0.0015 / 0.0012 | 0.0023 / 0.0020 | 0.0022 / 0.0021 | 0.0015 / 0.0014 |
| s0_init | 28 | −0.0001 | −0.0003 | — | −0.0001 | −0.0004 | −0.0004 | 0.0000 | 0.0000 | −0.0001 |

- **Rule application:**
  - "Nonlinear lookahead": Δ_ker(4) ≥ 0.01 holds everywhere, but the ratio ≥ 3 fails everywhere. Not met.
  - "Shallow, confirmed": Δ_ker(4) and Δ_ker(8) exceed 0.005 at every decision layer. Not met.
  - So the outcome is **"inconclusive"**.
- **K-1b rule:** G(k) ≥ 0.01 is met nowhere (largest 0.0028). **No kernel history gain.**
- **Seed band:** at L24, Δ_ker(4) spans 0.0256–0.0274 across the five seeds; at L28, 0.0224–0.0233. `s0_10B_d` matches
  `s0_2.5B_d` within 0.001 at the decision layers.
- **Controls:**
  - shuffled-target kernel R² ≤ +0.0014 at every model-layer (−0.0036 … −0.0025 at the decision layers): passes;
  - the untrained model gives |Δ| ≤ 0.002 at every target.
- **Non-decision layers:**
  - L12: Δ_lin(4) 0.007–0.008, Δ_ker(4) 0.009–0.010, ratio 1.22.
  - L16: 0.016–0.017 vs 0.018–0.019, ratio 1.12–1.13.

**Scale** (absolute test R², `s0_2.5B_d` L24, raw targets):

| Feature set | k = 1 | k = 4 | k = 8 | k = 16 | block |
|---|---|---|---|---|---|
| m (linear history) | 0.246 | 0.196 | 0.174 | 0.153 | 0.134 |
| [z; m] | 0.384 | 0.219 | 0.180 | 0.154 | 0.185 |
| μφ (kernel history) | 0.252 | 0.201 | 0.177 | 0.155 | 0.148 |
| [φ(z); μφ] | 0.417 | 0.226 | 0.183 | 0.156 | 0.204 |
| [z; m; μφ] | 0.384 | 0.221 | 0.183 | 0.156 | 0.194 |

### 3.3 Why "inconclusive" and not "shallow, confirmed": the γ mismatch

- **The 0.005 bound came from A1's ≤ 0.002,** which A1 measured with:
  - residual targets (z minus the document mean);
  - γ chosen on validation from N7's grid {0.5, 0.8, 0.9, 0.95, 0.98, 0.99}.
- **The task fixed γ = 0.95 and raw targets.** A slow running mean leaves recent-token information in z_t, which
  predicts z_{t+4} through short-range continuity. So the linear increment is 0.020–0.026, about 10 × A1's value, before
  any nonlinearity.
- **The pipeline reproduces A1 in A1's setting** (linear, descriptive, recorded in every K-1 output):

| Target, γ | L20 | L24 | L28 | A1 |
|---|---|---|---|---|
| residual e_{t+4}, γ on grid (0.5) | 0.0016–0.0018 | 0.0014–0.0015 | 0.0011–0.0012 | ≤ 0.002 |
| residual e_{t+1}, γ on grid (0.5) | 0.026–0.027 | 0.024–0.025 | 0.021 | ≈ 0.02 |
| raw z_{t+4}, γ on grid (0.8) | 0.0072–0.0073 | 0.0058–0.0064 | 0.0048–0.0051 | — |
| raw z_{t+4}, γ = 0.95 (the rule's setting) | 0.025–0.026 | 0.023–0.024 | 0.020–0.021 | — |

  - Even with γ on the grid, the raw-target linear increment is at or above 0.005 (0.0048–0.0073).
  - The rule was out of reach at γ = 0.95 for any readout. This is the reason for decision 1 and recommendation 2 in §2.
- The kernel analogue of the first row was not run: μφ exists only at γ = 0.95. That is the optional run in decision 1.

### 3.4 What the kernel adds beyond linear (descriptive)

Δ_ker(k) − Δ_lin(k), L24 and L28, all five 2.5B seeds:

| k | 1 | 2 | 4 | 8 | 16 | block |
|---|---|---|---|---|---|---|
| excess | +0.021 … +0.027 | +0.009 … +0.011 | +0.0027 … +0.0033 | −0.0004 … −0.0002 | −0.0006 … 0.0000 | +0.0049 … +0.0055 |

- The nonlinear readout's gain is at k = 1–2: it predicts the next one or two states better. From k = 4 it adds ≈ 0.003,
  and nothing at k ≥ 8.
- **Full readouts:** [φ(z); μφ] beats [z; m] by 0.006–0.008 at k = 4 and 0.002–0.003 at k = 8. About half to
  two-thirds of that comes from the kernel history: μφ beats m by 0.003–0.005 at k = 4.
- **Block target:** the largest kernel effect seen.
  - Full readouts differ by +0.016–0.020 R², of which +0.011–0.015 is the kernel history alone.
  - G(block) = 0.0065–0.0090 at L24/28 and 0.012 at L16 (seed-0 models).
  - The block target is not covered by the K-1b rule (raw k ≥ 4 only). It is the one place where a kernel history comes
    near the 0.01 bar.

### 3.5 Readout family, convergence and bandwidth

- **Readout family:** n ≈ 557,000 ≫ D, so this is a random-features regression with D = 8,192 cosine features, not a
  kernel ridge over all rows (Amendment 1). The verdict covers this family.
- **Stability check (D = 4,096 → 8,192, an independent draw):**
  - All 18 trained model-layers are "not converged" under the 0.002 tolerance (`s0_init` converged at 4,096). Per the
    prereg, the D = 8,192 values are used.
  - **Largest changes:** Δ_ker(1) 0.0104, Δ_ker(2) 0.0048, block G 0.0041; Δ_ker(4) 0.0011, Δ_ker(8) 0.0007,
    Δ_ker(16) 0.0011; G(k ≥ 4) ≤ 0.0013.
  - **Direction:** Δ_ker rises with D at k ≤ 4 (≈ +0.001 at k = 4) and falls slightly at k = 8.
  - Reaching 3 × Δ_lin(4) would need Δ_ker(4) ≈ 0.07, a further ≈ 0.045. So the ratio verdict does not hinge on D.
- **Bandwidth:**
  - σ_med ≈ 21.8–22.5 at every model-layer, close to √(2 × 256) ≈ 22.6 for whitened 256-d coordinates.
  - Validation picks 2 × σ_med (the top of the grid) at L16–28 and 1 × at L12.
  - At σ = 2 × σ_med a typical pair has kernel value ≈ exp(−0.125), so the preferred kernel is smooth, close to a
    low-order polynomial.
  - The narrowest kernel (0.5 ×) validates worst; 1 × and 2 × are nearly tied (0.2479 vs 0.2495, `s0_2.5B_d` L24).
  - **Limitation:** a still wider σ was not tried, but it would be even closer to linear.

---

## 4. K-2: where and how does generated text depart from human text?

### 4.1 Design (as run)

- **Samples:** E7's test split, **all 5,000 contexts**. The task says 2,000; E7's test split has 5,000 and its OOD
  split 2,000. Per context:
  - the gold block;
  - T4: `s0_10B_d`'s first valid proposal sample, excluding samples equal to the gold (39,981 of 40,000 valid);
  - the held-out generator: `s1_5B_d`'s first sample.
  - OOD gold: E7's OOD split, 2,000 contexts.
- **States:** `s0_10B_d` reading 256 context tokens + the 16-token block, through E7's own forward (varlen, bf16
  autocast), at layers 4, 8, 12, 16, 20, 24 and 28.
  - Recomputed: E7's stored features hold only layer-24 summaries.
  - Kept: the 16 block states and the context mean (positions 1–255).
- **Coordinates:** whitened PCA-256 per layer, fitted on 30,000 E7-train gold blocks × 16 positions.
- **Parts:**
  - full: every block state;
  - slow: block mean − context mean, one per block;
  - fast: block state − block mean.
- **Measure:** BW² = ‖Δμ‖² + Bures², in float64 by eigendecomposition.
- **Design:**
  - matched samples, 2,000 contexts per side, disjoint;
  - the floor is gold(A) vs gold(B);
  - comparisons: gold(A) vs T4(B), gold(A) vs held-out(B), and gold(A) vs OOD gold (2,000);
  - point estimates are the mean over 20 disjoint draws.
- **Uncertainty:** 500 bootstrap replicates. See §4.2.

### 4.2 Amendment 2: the bootstrap was biased (post hoc, committed before its output)

- **What the prereg specified:** percentile CIs from resampling contexts with replacement.
- **Why that fails here:**
  - Duplicate contexts shrink the effective sample size.
  - BW² between finite samples is dominated by estimation noise that scales with that size.
  - So the bootstrap floor is 1.96 × the point floor, and the CIs on absolute BW² do not contain the point estimates
    (for example, T4 at L16, full: point 2.29, CI [4.14, 4.54]).
- **The fix:**
  - The same 500 draws, checked identical to `k2.json`, are recomputed, keeping each replicate's **excess over its own
    floor**, BW²(gold, X) − BW²(gold, gold′). The shared bias cancels to first order.
  - The bootstrap excess means sit at or slightly below the point excesses, so the intervals are slightly conservative.
- **Caution:** within-replicate *ratios* are still pulled toward 1, so only the excess intervals are used.
- The original CIs remain in the metrics file. The point estimates and the departure rule are unchanged.

### 4.3 Results

BW² against gold as a multiple of the split-half floor (point estimates; full tables in `reports/kernel_checks.md`):

| Layer | full: T4 / held-out / OOD | slow: T4 / held-out / OOD | fast: T4 / held-out / OOD |
|---|---|---|---|
| 4 | 1.05 / 1.06 / 1.83 | 1.01 / 1.01 / 1.21 | 1.05 / 1.06 / 1.65 |
| 8 | 1.05 / 1.06 / 2.84 | 1.00 / 1.01 / 1.30 | 1.05 / 1.07 / 2.14 |
| 12 | 1.07 / 1.10 / **3.14** | 1.00 / 1.00 / 1.32 | 1.08 / 1.10 / 2.40 |
| 16 | 1.09 / 1.13 / **3.55** | 1.01 / 1.02 / 1.38 | 1.09 / 1.13 / 2.66 |
| 20 | 1.05 / 1.07 / **3.75** | 1.01 / 1.02 / 1.41 | 1.07 / 1.10 / 2.65 |
| 24 | 1.02 / 1.03 / **4.77** | 1.00 / 1.00 / 1.54 | 1.06 / 1.08 / **3.49** |
| 28 | 1.01 / 1.02 / **4.60** | 1.00 / 1.00 / 1.53 | 1.05 / 1.07 / **3.64** |

- **Departure layer** (first layer > 3 × the floor): **none**, for either generator, in any part.
  - OOD crosses at L12 (full) and L24 (fast), and never in the slow part.
  - In the full and fast parts, OOD's excess is 13–240 × the generated excess.
- **Is there any excess at all?** (Amendment 2 intervals; 42 generated intervals = 7 layers × 3 parts × 2 generators)
  - **T4:** no interval excludes 0. The closest are L16 full and fast, with 5% and 4% of replicates ≤ 0.
  - **Held-out:** above 0 at L16 full (+0.06 … +0.41), L16 fast (+0.03 … +0.25) and L12 fast (+0.01 … +0.27).
  - These 3 of 42 sit at mid-depth, where T4 also comes closest.
- **Slow vs fast:**
  - The slow part is at the floor (1.00–1.02 ×; every interval includes 0). Block means, relative to their context, look
    human.
  - Whatever excess exists is in the fast part: within-block covariance.
- **Mean vs covariance** (full part, share of the *excess* that is the mean term, T4): 3% at L4, 14% at L12, 22% at
  L16, 29% at L20, 38–39% at L24–28. The excess itself peaks at L16 and shrinks after.
- **Held-out vs own samples:** the held-out generator is further from gold than T4 at every layer of the full and fast
  parts. This matches E7's two-way accuracies: held-out 0.706, T4 0.651 (V1).

### 4.4 Reading

- E7's energy heads separate generated from human blocks at 0.65–0.71 two-way accuracy.
- K-2 shows that, *as populations*, generated and human blocks have the same mean and covariance in the reader's state
  space, within sampling noise, at every depth.
- So E7's signal must be one of:
  - **per context:** a gold block vs a sample *for the same context*, a paired difference that marginal moment
    comparisons average away;
  - **beyond second moments.**
- **Not tested here:** a kernel-space (lifted) BW, as in the source paper, would see beyond second moments. The task
  specified BW on Gaussian fits of the PCA-256 states, and that is what was run.

---

## 5. K-3: BW geometry across depth and training (descriptive, optional)

### 5.1 Design (as run)

- **States:** RMS-normalized residual states h / rms(h) in the raw 1,024-d basis (every state has norm 32, so BW² is on
  one scale across layers). `probe_id`, all 2,000 documents, positions t ≥ 1.
- **Depth:** BW² between adjacent layers 0 → 1 … 27 → 28, for `s0_2.5B_d` and `s0_10B_d`.
- **Training:** layers 16, 24 and 28, between seed 0's trunk checkpoints (steps 1,907 / 3,815 / 7,629 = 2.0B / 4.0B /
  8.0B tokens) and between the decayed 2.5B / 5B / 10B models.
- **Floor:** two fixed document halves per model and layer.
- **Run:** 7 min.

### 5.2 Across depth

| Into layer (block) | 1 | 2 | 3 | **4 (attn)** | 5 | 6 | 7 | **8 (attn)** | 9 | 11 | **12 (attn)** | 13 | 15 | **16 (attn)** | 17 | 19 | **20 (attn)** | 21 | 23 | **24 (attn)** | 25 | 27 | **28 (attn)** |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s0_2.5B_d BW² | 1,047 | 60.9 | 27.1 | **39.3** | 16.1 | 12.5 | 13.0 | **17.5** | 10.2 | 10.9 | **13.5** | 6.0 | 8.3 | **8.9** | 4.7 | 8.4 | **11.4** | 5.4 | 4.4 | **11.1** | 5.1 | 24.8 | **130.8** |
| s0_10B_d BW² | 1,242 | 26.4 | 21.0 | **25.1** | 9.3 | 7.8 | 9.8 | **9.6** | 5.2 | 5.5 | **6.6** | 3.1 | 4.7 | **3.9** | 2.8 | 5.6 | **6.5** | 4.0 | 3.4 | **6.5** | 3.2 | 4.8 | **40.0** |

(Every step is in `reports/kernel_checks.md`.)

- **The attention blocks stand out.** The layout is [GDN, GDN, GDN, GatedAttn] × 7.
  - Every attention step moves the distribution more than the GDN step after it, in both models (6 of 6 testable).
  - It is also more than the step before it in 7 of 7 cases (2.5B) and 5 of 7 (10B; into layers 8 and 16 the preceding
    GDN step is slightly larger: 9.8 vs 9.6, 4.7 vs 3.9).
  - The mean term's share also peaks at every attention step in 2.5B (0.28, 0.18, 0.15, 0.25, 0.32, 0.41, 0.80).
- **Shape:**
  - a very large first step (embedding into block 1);
  - large early steps (layers 1–4);
  - a calm middle: steps into layers 13–26 are BW² 2.8–11; at layers 21–26 they are 0.9–2.2 × the floor, apart from the
    attention step into layer 24;
  - a large last step into layer 28, dominated by the mean (share 0.66–0.80), consistent with the final block preparing
    the unembedding.
- **More training, smaller steps:** `s0_10B_d`'s steps are 1.2–2.3 × smaller than `s0_2.5B_d`'s through the middle, and
  its steps into layers 25 and 26 are at its floor.
- **E1's cross-seed CKA dip (layers 14–20):** no BW² feature marks it. It sits in the calm middle. The floor
  (document-to-document spread) starts to rise there: 2.5B 1.3–1.4 up to L15, 1.6 at L16, 2.3 at L20, 3.9 at L26.

### 5.3 Across training

| Group | Layer | early pair BW² (mean share) | late pair BW² (mean share) | floors |
|---|---|---|---|---|
| trunk | 16 | 2.0B → 4.0B: 66.6 (0.31) | 4.0B → 8.0B: 17.9 (0.51) | 1.75 / 0.97 / 0.87 |
| trunk | 24 | 36.0 (0.31) | 13.8 (0.42) | 3.31 / 2.36 / 2.29 |
| trunk | 28 | 35.0 (0.43) | 40.8 (0.52) | 3.11 / 2.55 / 2.59 |
| decayed | 16 | 2.5B → 5B: 49.1 (0.30) | 5B → 10B: 13.1 (0.67) | 1.61 / 0.92 / 0.94 |
| decayed | 24 | 26.9 (0.30) | 9.5 (0.56) | 3.36 / 2.47 / 2.60 |
| decayed | 28 | 67.7 (0.71) | 46.9 (0.65) | 3.57 / 3.12 / 3.15 |

- Training moves states 3.7–60 × the larger floor for every pair.
- **The movement slows:** the later pair spans twice as many tokens yet moves less. The exception is L28 on the trunk
  (35 → 41).
- **Shift vs reshape:** early training is mostly reshaping (Bures 57–69% from 2.0B to 4.0B). Later training shifts more
  (mean 42–52% on the trunk, 56–67% between the decayed 5B and 10B). At L28 the decayed models differ mostly by the mean
  (65–74%).
- The floors fall with training at L16 (1.75 → 0.87): documents become more alike in their middle-layer state
  distribution.

---

## 6. Deviations and amendments (complete list)

| What | Task / prereg | As run | Why | Where recorded |
|---|---|---|---|---|
| Positions | t ≥ 32 | 32 ≤ t ≤ 495 | one design matrix for all targets (t + 16 ≤ 511) | prereg K-1 Data |
| Coordinates | train-only PCA | train-only, refitted per model-layer; N7's stored R4 not reused | N7's R4 overlapped test documents | prereg K-1 Coordinates |
| Feature scaling | per column | one factor per block | per-column scaling changes the kernel the RFF approximates | Amendment 1 (before output) |
| RFF test | exact kernel ridge within 0.01 at D = 4,096 | dual-form exactness (1e-6) + convergence at D = 65,536 | D = 4,096 is too few features for 0.01 on 2,000 points; code exact | Amendment 1 (before output) |
| Convergence | < 0.002 | not met at 18 of 19 model-layers (k ≤ 2, block G) | D = 8,192 values used, as specified | §3.5 |
| γ | 0.95, "the same as N7" | 0.95 | N7 chose γ on validation; reported alongside, descriptive | prereg note; §3.3 |
| K-2 contexts | 2,000 | 5,000 (test); 2,000 per side in each comparison | E7's test split has 5,000 | prereg K-2 Data |
| K-2 uncertainty | 500-sample bootstrap CIs | excess over the floor within each replicate | with-replacement resampling biases BW² upward | Amendment 2 (post hoc, before its output) |
| CKA dip | "layers 15–20" | compared with E1's cross-seed CKA (lowest at L14–20) | the only CKA dip in E1 | §5.2 |

---

## 7. Cost, timeline, reproducibility

**Spark time:**
- K-1: 164 min (19 model-layers);
- K-2: 37 min, of which 18 min recomputed E7's states;
- K-2's Amendment 2 bootstrap: 18 min;
- K-3: 7 min;
- **total ≈ 3.75 h;** K-1 + K-2 ≈ 3.65 h, under the 6-hour line.
- The jobs ran below the swe Stage-1 work, with A s0's Swedish benchmarks interleaved (2026-12-07 21:20–21:54).

**Commits (branch `swe`):**

| Commit | Content |
|---|---|
| `c3fb441` | prereg, before any output |
| `30281f2` | RFF / ridge / BW code, K-1 stage, Amendment 1 |
| `8881351` | K-2 stage |
| `ed6fd06` | K-3 stage, report builder |
| `9bf209e` | K-1 results |
| `896ece2` | Amendment 2, before its output |
| `2584783` | K-2 results |
| `f6752b7` | K-3 results |

**Rerun:**
- `.venv/bin/python -m tcelm.analysis.kernel_checks k1 <model> <layers>` / `k2` / `k2boot` / `k3 depth|train`
- then `.venv/bin/python scripts/kernel_checks_report.py`.
- Raw stage outputs are in `analysis_cache/kernel/` (not in git: states and coordinates).
