# Preregistration: kernel re-tests of A1's lookahead and a Bures–Wasserstein decomposition of E7 (K-1, K-1b, K-2, K-3)

**Status:** committed before any analysis output exists. Changes go in as dated amendments below.
**Source:** `TASK_kernel_checks_2026-12-07.md` (planning agent). Inspired by Raffo, Santoro & Panaretos, "Generative
Flows via Lifted Gaussian Transport" (arXiv:2612.06580): kernel mean and covariance embeddings, and the closed-form
Bures–Wasserstein (BW) geometry between Gaussians.
**Machine:** the Spark only, through `configs/queues/spark.queue` (memguard, the shared GPU lock). Priority is below any
job that gates H100 time, the swe Stage-1 post-run jobs included.
**Code:** `tcelm.analysis.kernel` (RFF features, moment-based ridge, BW), `tcelm.analysis.kernel_checks` (K-1/K-1b,
K-2, K-3 stages), `scripts/kernel_checks_report.py`. CPU tests: `tests/test_kernel.py`.
**Outputs:** `reports/kernel_checks.md` (one section per item, each with its rule and verdict),
`reports/kernel_checks_metrics.json`, `reports/figures/kernel_*.png`; raw stage outputs in
`analysis_cache/kernel/`.

---

## K-1. Is "lookahead is one token deep" a linear-probe limit?

**Why.** A1 (N7 / N10) found that the state adds ΔR² ≈ 0.02 to a running mean of past states at k = 1 and ≤ 0.002 at
k ≥ 4, with linear ridge readouts. If a nonlinear readout finds real lookahead at k ≥ 4, E2 with a nonlinear head would
become a question again.

### Data

- **Models and layers:**
  - `s0_2.5B_d` and `s0_10B_d` at layers 12, 16, 20, 24 and 28;
  - `s1_2.5B_d` … `s4_2.5B_d` at layers 24 and 28 (with `s0_2.5B_d`, the 5-seed band);
  - `s0_init` at layer 28 (untrained reference).
- **Documents:** `probe_id` (2,000 documents, 512 tokens each from the document's first token), E1's probe split:
  train 1,200 / val 300 / test 500.
- **States:** `tcelm.analysis.extract.forward_states`, the same forward as N7.
- **Positions:** 32 ≤ t ≤ 495 for every target, so every target exists at every used position (t + 16 ≤ 511). N7
  used t < 512 − k per target; one common position set lets all targets share one design matrix.

### Coordinates

- Whitened PCA-256 (E1's R4 recipe: `representations.fit_layer` then `affine(…, "R4")`), **refitted per model and
  layer on the train documents only** (positions t ≥ 1, E1's convention).
- **Difference from N7:** N7 used E1's stored R4, fitted on the `probe_id` fit half, which overlaps the test documents.
  The task asks for train-only coordinates. The linear baselines are recomputed in these coordinates, so linear and
  kernel numbers compare directly; A1's published values are not reused.

### Features

- **Random Fourier features** for the RBF kernel k(z, z') = exp(−|z − z'|² / (2σ²)):
  φ(z) = √(2/D) cos(Wᵀz / σ + b), W ~ N(0, I₂₅₆) of shape 256 × D, b ~ U[0, 2π). Fixed generator seed 20261207 per D
  (the same W, b for every model and layer).
- **D = 4,096.**
- **Bandwidth:** σ_med = the median pairwise Euclidean distance of z over a fixed sample of 20,000 train tokens
  (positions 32–495, seed 20261207), per model and layer. Candidates σ ∈ {0.5, 1, 2} × σ_med.
  - **Choice:** per model and layer, the σ with the highest validation R² of the full kernel readout
    [φ(z_t); μφ_t], averaged over the five targets z_{t+k}.
- **Stability check:** the chosen σ is repeated at D = 8,192 (an independent draw).
  - Every Δ_ker(k) and G(k) (5 raw targets and the block target) must change by < 0.002 R².
  - Otherwise that model and layer is reported as "not converged", and its D = 8,192 values are used.

### History summaries

Causal and reset at each document start (each document is its own sequence); γ = 0.95; x̄_0 = x_0,
x̄_t = γ x̄_{t−1} + (1 − γ) x_t.
- **linear:** m_t = EMA of z;
- **kernel:** μφ_t = EMA of φ(z), a running kernel mean embedding.

**Note:** N7 chose γ for its lookahead on validation from {0.5, 0.8, 0.9, 0.95, 0.98, 0.99}. The task fixes γ = 0.95.
Also reported, descriptive only: Δ_lin(k) with γ chosen on validation from N7's grid.

### Targets

- **Raw:** z_{t+k}, k ∈ {1, 2, 4, 8, 16}. **The rules below use these.**
- **Block (R2-A's target):** mean(z_{t+1…t+16}) − m_t.
- **Residual (A1's target), descriptive only:** e_{t+k} = z_{t+k} − μ_doc, k ∈ {1, 4, 8, 16}, with μ_doc the mean of
  z over the document's 512 positions. This links the new numbers to A1's ≤ 0.002.

### Readouts

- **Ridge regression with an intercept:**
  - features and targets centred on train means;
  - every feature column scaled to unit train SD (so one λ suits mixed blocks);
  - λ = λ_rel × the mean eigenvalue of the train Gram matrix, λ_rel ∈ {1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1};
  - λ_rel chosen per feature set and target by validation R².
- **R²** on test documents, variance-weighted over the 256 target dimensions as in N7:
  R² = 1 − Σ SSE / Σ SST, with SST about the test mean.
- **Computed from sufficient statistics.** One pass per model, layer, σ and D accumulates Σx, Σxxᵀ, Σy, Σxyᵀ and
  Σ|y|² per split (float64 accumulators). Validation and test SSE follow exactly from these moments; a CPU test checks
  them against direct predictions.
- **Feature sets:**
  - m_t; z_t; [z_t; m_t];
  - μφ_t; φ(z_t); [φ(z_t); μφ_t];
  - [z_t; m_t; μφ_t].

### Measures

All in test R², per target.
- **Linear increment:** Δ_lin(k) = R²([z_t; m_t]) − R²(m_t).
- **Kernel increment:** Δ_ker(k) = R²([φ(z_t); μφ_t]) − R²(μφ_t).
- **History gain (K-1b):** G(k) = R²([z_t; m_t; μφ_t]) − R²([z_t; m_t]).

### Controls

- **Shuffled target:**
  - a fixed derangement π of the documents within each split (seed 20261207);
  - the target of document d at position t is taken from document π(d) at the same position;
  - readouts are fitted and λ-selected on the shuffled train and validation pairs, and evaluated on the shuffled test
    pairs.
  - **Rule:** the kernel R² ([φ(z_t); μφ_t]) must be < 0.005 for every raw target and the block target, at every model
    and layer. Otherwise K-1 stops and the leakage or overfitting problem is reported.
- **Untrained model** `s0_init` at layer 28, for reference.

### Readout rules

Pre-registered. The decision layers are 20, 24 and 28. Δ(k) means the raw target z_{t+k}.

- **"Shallow, confirmed":** all of the following hold. E2's closure stands, now also for nonlinear readouts.
  - Δ_ker(4) ≤ 0.005 and Δ_ker(8) ≤ 0.005 at layers 20, 24 and 28 for both `s0_2.5B_d` and `s0_10B_d`;
  - the same at layers 24 and 28 in all five 2.5B seeds.
- **"Nonlinear lookahead":** at some layer L in {20, 24, 28}, Δ_ker(4) ≥ 0.01 and Δ_ker(4) ≥ 3 × Δ_lin(4), in every
  2.5B seed tested at L. That is seed 0 at layer 20, and seeds 0–4 at layers 24 and 28. `s0_10B_d`'s values at L are
  reported alongside.
  - Report to the planner at once, at the top of the note. Reopening E2 with a nonlinear head is an owner decision.
- **Otherwise "inconclusive":** report the numbers. Nothing changes.

---

## K-1b. Does a kernel history add beyond the linear running mean? (same runs)

**Why.** H4's register carried linear running means and was redundant. A kernel mean embedding is a history of
higher-order statistics, which the model might not already hold.

**Rule:**
- **"Kernel history adds":** G(k) ≥ 0.01, for some k ∈ {4, 8, 16} and some layer L ∈ {24, 28}, in all five 2.5B seeds
  at that L. Layer 20 (seed 0) and `s0_10B_d` are reported alongside.
  - Then record a "kernel register" idea in the backlog, with the numbers.
- **Otherwise:** H4's redundancy reading also holds for higher-order history.

**Optional generality**, only if K-1's verdict is "nonlinear lookahead" or K-1b's is "kernel history adds":
- the same decision measures on SmolLM2-360M and Qwen3.5-0.8B, at the last layer;
- through N10's code path (`tcelm.analysis.cross_model`, probe_ood, per-model R4).

---

## K-2. Where and how does generated text depart from human text? (descriptive; extends E7)

### Data

- **E7's test split: all 5,000 contexts.** The task says 2,000; E7's test split has 5,000 and its OOD split 2,000.
  - **Gold:** the true block.
  - **T4:** `s0_10B_d`'s 8 proposal samples, minus those equal to the gold (E7's `candidate_list`).
  - **Held-out generator:** `s1_5B_d`'s 4 samples.
- **States:** `s0_10B_d` reading context (256 tokens) + block (16 tokens), through E7's own forward
  (`tcelm.e7.energy.forward`, varlen, bf16 autocast), at layers 4, 8, 12, 16, 20, 24 and 28.
  - Kept: the 16 block positions (256–271) and the mean over context positions 1–255.
  - The stored E7 features hold only layer-24 summaries, so the states are recomputed (forward passes only).
- **Coordinates:** whitened PCA-256 (R4 recipe), fitted per layer on the gold block states of E7's train split (all
  30,000 contexts × 16 positions).
- **OOD reference:** gold blocks of E7's OOD split (2,000 contexts; the same coordinates).

### Measure

Per layer, part and comparison.
- **Gaussian fits:** sample mean μ and covariance Σ (ddof 1).
- **BW²** = ‖μ₁ − μ₂‖² + Bures²(Σ₁, Σ₂), where Bures²(Σ₁, Σ₂) = tr Σ₁ + tr Σ₂ − 2 tr((Σ₁^½ Σ₂ Σ₁^½)^½). Computed in
  float64 by eigendecomposition, with eigenvalues clamped at 0.
- **Reported:** BW², the mean term, the Bures term, and the mean term's share.

**Parts:**
- **full:** every block state (16 per block);
- **slow:** one vector per block, the block's mean state minus the context's mean state;
- **fast:** each block state minus its block mean (16 per block).

### Design

Matched sample sizes, so the noise floor is comparable. BW² estimates are biased upward by an amount that depends on
the sample sizes.
- Every comparison uses two samples of **2,000 contexts each**, from disjoint contexts.
  - For a context, the sample is either its gold block, or **one** generated block: the first valid T4 sample, or the
    first held-out sample.
  - Each replicate draws two disjoint random sets A and B of 2,000 test contexts.
- **Comparisons:**
  - **split-half floor:** gold(A) vs gold(B);
  - **gold vs T4:** gold(A) vs T4(B);
  - **gold vs held-out:** gold(A) vs held-out(B);
  - **gold test vs gold OOD:** gold(A) vs OOD gold (all 2,000).
- **Point estimates:** the mean over 20 replicates (seeds 0–19).
- **Uncertainty:** 500 bootstrap replicates, contexts resampled with replacement within the test split and within the
  OOD split before the A/B draw. Percentile 95% CIs.
- **Also reported, descriptive:** each comparison with all generated samples (8 T4 and 4 held-out per context)
  against all 5,000 gold blocks. These are not used for the departure layer.

### Report

Descriptive; no rule decides anything.
- **The departure layer:** the first layer where BW²(gold, T4), full part, exceeds 3 × the split-half floor (point
  estimates). The same for the held-out generator, and for the slow and fast parts.
- The mean-vs-covariance shares by depth.
- Whether the departure sits in the slow or the fast part: each part's BW² relative to its own floor.
- Whether the held-out generator departs at the same layers.
- Gold test vs gold OOD, as a scale reference for a real distribution shift.

**Cost check:** after the K-1 setup, an estimate is reported. If K-1 plus K-2 would exceed 6 Spark-hours, the planner
is told before K-2 starts.

---

## K-3. BW geometry across depth and training (descriptive; only if K-1 and K-2 are done and the Spark is idle)

- **States:** RMS-normalized residual states h / rms(h), in the raw 1,024-dimensional basis, which the residual stream
  shares across layers. `probe_id`, all 2,000 documents, positions t ≥ 1.
- **Across depth:**
  - for `s0_2.5B_d` and `s0_10B_d`: BW² between Gaussian fits of adjacent layers (0 → 1 … 27 → 28), split into mean and
    Bures terms;
  - compared with E1's CKA dip at layers 15–20.
- **Across training:** at layers 16, 24 and 28, BW² between:
  - seed 0's trunk checkpoints `s0_2.0B_s` / `s0_4.0B_s` / `s0_8.0B_s` (steps 1,907 / 3,815 / 7,629);
  - the decayed `s0_2.5B_d` / `s0_5B_d` / `s0_10B_d`.
  This shows whether training moves the state distribution by shifting it (the mean term) or reshaping it (the Bures
  term).
- **Floor:** split-half (documents) per model and layer.

---

## Tests (CPU, before any run)

- The RFF ridge reproduces an exact kernel ridge on a 2,000-point sample within 0.01 R².
- The Bures term is 0 for identical Gaussians and matches a closed-form 2-D case (commuting covariances, and a
  non-commuting case checked against a direct matrix square root).
- The EMA of φ matches a naive loop.
- The moment-based validation and test SSE match direct predictions.
- The derangement has no fixed points and stays within each split.

## Notes to the planner

- After K-1 (with K-1b): a short note. A "nonlinear lookahead" verdict goes at the top.
- After K-2: another short note.

## Amendments

### Amendment 1 (2026-12-07 evening, before any analysis output): feature scaling per block; the RFF test

**K-1 readouts, scaling, replaced:**
- Each feature **block** (z, m, φ, μφ) is scaled by one factor to unit mean column variance on train. Columns are no
  longer scaled one by one.
- **Why:**
  - Per-column scaling reweights the random features and so changes the kernel that the φ block approximates. On the
    toy data, RFF column SDs span 0.04–1.0 (× 1/√D).
  - One factor per block keeps the kernel exact, and still puts the blocks on one scale for a single λ.
  - λ = λ_rel × the mean eigenvalue (= the train row count) is unchanged.

**Tests, the RFF item, replaced** (the code was correct; D = 4,096 is not enough to reach the 0.01 bound on 2,000
points):
- **Exactness:** `ridge_path` on RFF features equals the dual form (centred kernel ridge with K = ΦΦᵀ) at every λ,
  within 1e-6.
- **Convergence:** RFF kernel ridge with D = 65,536 reproduces the exact RBF kernel ridge on a 2,000-point sample within
  0.01 test R² (d = 32).
- **Toy record** (exact vs RFF test R², λ by validation, n = 2,000; mean |K̂ − K| in brackets):

| d | exact | D = 4,096 | D = 16,384 | D = 65,536 |
|---|---|---|---|---|
| 6 | 0.742 | 0.693 (0.009) | 0.724 (0.005) | 0.725 (0.002) |
| 32 | 0.748 | 0.710 (0.009) | 0.738 (0.004) | 0.744 (0.003) |
| 64 | 0.518 | 0.283 (0.013) | 0.459 (0.005) | 0.513 (0.003) |
| 256 | 0.049 | 0.046 (0.011) | 0.047 (0.005) | 0.048 (0.002) |

- **What this means for K-1:**
  - K-1 has n ≈ 557,000 train rows ≫ D, so its RFF readout is a random-features regression with D nonlinear features,
    not a kernel ridge over all rows.
  - The D = 8,192 stability check is what tests whether that readout has converged. Its result is reported per model
    and layer, and the report states the readout family the verdict covers.

### Amendment 2 (2026-12-08 00:05, post hoc: after K-2's output; descriptive only): K-2's uncertainty

**Found in K-2's output:**
- The percentile CIs on BW² do not contain the point estimates. Example: full part at layer 16, T4 BW² 2.29 with CI
  [4.14, 4.54]; floor 2.10 with CI [3.98, 4.35].
- **Cause:** the bootstrap resamples contexts with replacement, so each side holds duplicate contexts. That shrinks the
  effective sample size, and every BW² estimate is biased upward by sampling noise, which depends on that size.
- So the CIs on absolute BW² describe a smaller effective sample, not the point estimates.
- The point estimates are unaffected: 20 disjoint A/B draws, no resampling.

**Added (descriptive):**
- The same 500 bootstrap replicates, with the same seeds and draws, are recomputed (`kernel_checks k2boot`). Each
  replicate now keeps its excess over its own split-half floor: BW²(gold, X) − BW²(gold, gold′), and the ratio.
- The shared duplicate bias cancels to first order in the difference.
- **Reported:** percentile 95% CIs of the excess and of the ratio, and the share of replicates with excess ≤ 0.
- **Check:** the recomputed raw-BW² percentiles must equal `k2.json`'s CIs (same draws).
- The original CIs stay in `k2.json` and are reported with this caveat.
- The departure-layer rule (point estimates, > 3 × floor) is unchanged.

### Amendment 3 (2026-12-08, before any K-1′ or K-3-follow-up output): K-1′ in A1's setting with an MLP readout; K-3 depth fingerprints of the intervention exports

**Source:** the planner's answers `TASK_answers_kernel_checks_2026-12-08.md` §3–§4. Spark only, below every job that
gates H100 time (the swe_llm stages included).

**Record (planner §2):** K-1's outcome stands as "inconclusive (rule mis-specified by the planner). Substantively,
kernel ≈ linear from k = 4 on." K-1′ is a new measurement with its own rule; it does not re-decide K-1.

#### K-1′: lookahead in A1's setting, two nonlinear families

- **Models and layers (15 model-layers):** `s0_2.5B_d` and `s0_10B_d` at L20, L24 and L28; `s1_2.5B_d` … `s4_2.5B_d`
  at L24 and L28; `s0_init` at L28 (untrained control).
- **Data, positions and coordinates:** exactly K-1's (cached z: whitened PCA-256 refitted on the train documents;
  positions 32–495; 1,200 / 300 / 500 documents).
- **Targets:**
  - A1's residual targets e_{t+k} = z_{t+k} − μ_doc for k ∈ {1, 4, 8} (μ_doc = the document's mean over its 512
    positions);
  - the block target mean(z_{t+1…t+16}) − m_t, with m_t at γ = 0.95 as in K-1 (R2-A's target; fixed, so the target
    does not depend on the history chosen below);
  - their shuffled-document versions (K-1's derangement).
- **History, chosen per target on validation from N7's grid {0.5, 0.8, 0.9, 0.95, 0.98, 0.99}:**
  - γ_lin by the validation R² of the ridge readout on m_γ alone (as N7 and K-1's descriptive grid);
  - γ_ker by the validation R² of the ridge readout on μφ_γ alone;
  - each shuffled target uses its real target's γ.
- **Readouts:**
  - **(i) linear:** ridge as in K-1. Δ_lin(k) = R²([z; m_γlin]) − R²(m_γlin).
  - **(ii) RFF:** K-1's validation-chosen σ for that model-layer (2 × σ_med at every K-1′ layer), D = 8,192 (K-1's
    D = 8,192 draw), ridge as in K-1. Δ_rff(k) = R²([φ(z); μφ_γker]) − R²(μφ_γker).
  - **(iii) MLP:** input [z_t; m_γlin,t], each block centred on train means and scaled by one factor to unit mean column
    variance (as the ridge). One hidden layer of width 1,024, GELU; output 256 (target centred on its train mean).
    - Loss: mean squared error summed over the 256 dimensions (the variance-weighted R² objective).
    - AdamW, learning rate 1e-3, weight decay 0, batch 4,096 rows reshuffled every epoch, at most 30 epochs.
    - Validation R² after every epoch; early stopping with patience 3; the best-validation epoch's weights are kept.
    - 3 restarts (seeds 0, 1, 2); the restart with the best validation R² is reported, on test.
    - Δ_mlp(k) = R²_MLP([z; m_γlin]) − R²_MLP(m_γlin), the history-only MLP trained the same way.
    - TF32 matmuls are allowed for MLP training only.
- **R²:** on test documents, variance-weighted over the 256 dimensions, as in K-1.
- **Controls:**
  - shuffled targets: the full RFF readout [φ; μφ] and the full MLP [z; m] must have test R² < 0.005 for every target
    at every model-layer, or K-1′ stops and the problem is reported;
  - the untrained model at L28, for reference.

**Rule** (k = 4 and k = 8, i.e. e_{t+4} and e_{t+8}; decision layers 20, 24 and 28):
- **"Shallow, confirmed for nonlinear readouts":** for both families F ∈ {RFF, MLP}, k ∈ {4, 8}, and every tested
  model-layer, Δ_F(k) ≤ 0.005 **and** Δ_F(k) ≤ 1.5 × Δ_lin(k).
  - Tested model-layers: `s0_2.5B_d` and `s0_10B_d` at L20, L24 and L28, and all five 2.5B seeds at L24 and L28.
- **"Nonlinear lookahead":** for some family F, some k ∈ {4, 8} and some layer L, Δ_F(k) ≥ 0.005 **and**
  Δ_F(k) ≥ 3 × Δ_lin(k), in every 2.5B seed tested at L (seed 0 at L20; seeds 0–4 at L24 and L28). `s0_10B_d` is
  reported alongside. Reported to the planner at once, at the top of the note.
- **Otherwise "inconclusive".**
- **Note, not a rule change:** in K-1's descriptive grid, A1-setting Δ_lin(8) is 0.0001–0.0016, so at k = 8 the
  1.5 × Δ_lin bound sits at the noise level of the readouts. Reported alongside, descriptive only: the seed SD of every
  increment over the five 2.5B seeds at L24 and L28, and the MLP's spread over its 3 restarts. The note says whether a
  failed bound lies within that noise; the verdict is the rule's.
- **Descriptive:** k = 1 and the block target, the absolute R² of every readout, and the chosen γ values.

**Cost estimate:** ≈ 10–14 min per model-layer (one linear grid pass; one RFF pass over the six γ values on train and
validation; one final RFF pass per distinct chosen γ_ker; 36 MLP fits), ≈ 3 Spark-hours for 15 model-layers.

#### K-3 follow-ups: depth fingerprints (descriptive; planner §4)

- **Measure:** K-3's depth profile unchanged (RMS-normalized states, raw 1,024-d basis, `probe_id`, positions t ≥ 1;
  BW² between adjacent layers 0 → 1 … 27 → 28 with mean and Bures terms; split-half floor per layer). Added: the
  mean direction's share of the state norm at each layer, √(1 − tr Σ / 1,024) = |μ| / √E|h|² (RMS-normalized
  states have |h|² = 1,024). It is analogous to, not identical with, S-e's measure.
- **Models:**
  - **4a / 4b at 1B tokens:** `hs_s1_1.0B_s` (S1, trainable log-unigram output bias, step 954) and `hs_s2_1.0B_s`
    (S2, mimetic attention init, step 954), against `s0_1.0B_s` (seed 0, step 954). Stable phase, one seed each.
  - **4b at 2.5B tokens:** `a1_h4_2.5B_d` (H4, context register into layer 15) and `a2_h6_2.5B_d` (H6, protected slow
    heads), against `s0_2.5B_d` (K-3's existing profile).
  - **Seed band at 2.5B:** `s1_2.5B_d` … `s4_2.5B_d`, so the 2.5B arms are read against five seeds (checklist: circuit
    placement against a seed band). No seed band exists at 1B (stable-phase exports exist for seed 0 only).
- **Reported (no rule):**
  - **4a:** for S1, S2 and seed 0 at 1B, the final step 27 → 28: BW², mean term, Bures term, mean share, and its ratio
    to the model's own median step over steps into layers 13–26 (scale-free); and the mean-direction norm share at
    layer 28. The question: does S1's final step shrink and its mean share fall?
  - **4b:** each arm's profile against its baseline, step by step. At 2.5B, steps where the arm lies outside the
    five-seed [min, max] of the adjacent BW² or the mean share are listed (with five seeds, a sixth model falls outside
    by chance about one time in three per measure, D-074, so isolated exceedances are not read). At 1B (one seed),
    differences are listed relative to the baseline's split-half floor at that layer.
- **Cost:** ≈ 1–2 min per model, 9 models.

### Amendment 4 (2026-12-08 05:00, post hoc: after K-1′'s output; descriptive only): the linear increment at every γ

- **Why.**
  - K-1′'s rule compares each family's increment with Δ_lin at the family's own validation-chosen γ (planner §3: γ
    chosen separately for m and μφ). The checklist rule adopted from the planner's §2 states bounds "at matched γ".
  - At k = 8 the two families' choices are near-ties: the validation R² at γ = 0.5 and γ = 0.8 differ by ≤ 0.0003 for
    both. Δ_lin(8) is 0.0001–0.0003 where 0.5 wins (L24) and 0.0012–0.0013 where 0.8 wins (L28).
  - The 1.5 × Δ_lin(8) bound failed for the RFF at 5 model-layers; at 4 of them γ_ker = 0.8 while γ_lin = 0.5.
- **What.** K-1′'s linear pass, unchanged (same data, positions, targets, moments and ridge path), re-run at all 15
  model-layers, keeping the test R² of m_γ and of [z; m_γ] at all six γ of N7's grid for every target
  (`k1plin` → `k1p_lin_L<l>.json`). Reported: Δ_lin(k; γ) at every γ, and each nonlinear increment next to Δ_lin at the
  same γ. The re-run's values at γ_lin must equal K-1′'s Δ_lin (a check that the pass is the same).
- **What it does not change.** K-1′'s verdict is the pre-registered rule's, computed as written (Amendment 3). This
  table is descriptive. Cost ≈ 1 min per model-layer.
- **Correction (05:15, after the diagnostic; wording only):** the "Why" above says the validation gap between γ = 0.5
  and 0.8 at k = 8 is ≤ 0.0003 for both families. That holds for the linear history (≤ 0.0003). For the kernel
  history it is ≤ 0.0007. The design is unchanged.
