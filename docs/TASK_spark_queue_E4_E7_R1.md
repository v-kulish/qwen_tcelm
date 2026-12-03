# TASK: Spark queue: E2 critical path, E1 finalization, E4, E7, R1

**Audience:** the Claude coding agent working in this repository.
**Owner:** the user. Questions and stop-reports go to the owner.
**Context:** follows `docs/TASK_baseline_E1.md`, `docs/TASK_E1.md`, `docs/TASK_E1_addons_E2_prep.md` and `E2_design_decisions_2026-12-03.md`. Everything there stays in force. All rules for the Spark GPU still apply: one GPU job at a time, `scripts/memguard.sh`, 75% memory cap, a Spark-side job queue.

**This document:**
1. orders the Spark queue so the E2 screen is never waiting on the Spark (section 1);
2. fixes what gets inserted when s4 finishes: the final E1 pass, then the final E0/G1 reports (section 2);
3. specifies three background experiments for the otherwise idle GPU: **E4** contextual displacement probes, **E7** energy reranking, **R1** weight-space head reading (sections 3–5).

**No new H100 spending** beyond what's already approved: the P6 cap, the pilot, the E2 screen cap of 55 GPU-h.

---

## 1. Queue and priorities

### 1.1 Priority classes

| Class | Meaning | Jobs |
|---|---|---|
| **P0: critical path** | Blocks the E2 pilot or screen. Runs first; preempts everything | E2 code per the decisions file §2; λ_ref and MTP calibration; E1 pass for s3; then, when s4 lands, the E1 pass for s4 and the final E0/G1 reports |
| **P1: background** | Runs whenever no P0 job is ready | E4, E7 phase A, R1 ground truth |
| **P2: later background** | After P1, or when P1 is waiting | E7 phase B, the E4 and R1 reports; the R1 blind reader (owner approval needed, section 5.5) |

**Preemption:** background jobs run as resumable stages of **at most ~1 hour** each, so a P0 job never waits more than an hour. When a P0 job becomes ready, finish the current background stage, run the P0 job, then resume.

### 1.2 Run order

| Order | Job | Class | Est. Spark time |
|---|---|---|---|
| 1 | **E2 implementation** (decisions file §2 and §7.1: centering buffer, fixed orthonormal P, no VICReg, shuffled-target control) with its tests | P0 (CPU) | — |
| 2 | **Calibration** (decisions file §3): r at λ = 1 for the final design at `s0_1.0B_s`, `s0_2.0B_s`, `s0_2.5B_d` → λ_ref = 0.07 / r(`s0_2.0B_s`); MTP r → its matched weight | P0 | ~1.5–2 h |
| 3 | **Dated amendment** to `docs/prereg/E2_screen.md` with the calibrated values; regenerate configs and the queue | P0 (CPU) | — |
| 4 | **E1 pass for `s3_2.5B_d`:** core pass, the 3 new seed pairs (s3 with s0, s1, s2), F3, X3 | P0 | ~1.5–2 h |
| 5 | **R1 ground truth** (section 5.2) | P1 | ~1 h |
| 6 | **E7 phase A:** data and candidates (section 4.2) | P1 | ~2–3 h (+ CPU) |
| 7 | **E4:** feature extraction, probes, Jacobian share (section 3) | P1 | ~5–6 h |
| — | **Insertion when s4 lands** (section 2) | P0 | ~3 h |
| 8 | **E7 phase B:** energy models and evaluation (section 4.3) | P2 | ~12–14 h |
| 9 | Reports: E4, E7, R1 (scoring) | P2 | — |
| 10 | R1 blind reader session: **owner approval needed** | P2 | Owner-set budget |

### 1.3 H100 side (for coordination)

After s4's H100 evaluation:
- the **pilot runs** (approved, ~1 GPU-h);
- it needs jobs 1–3, so they must be finished by then (s4 is due ≈ Fri 04:30);
- after the pilot, **stop the VM** and wait for the owner's go on the screen.

If jobs 1–3 aren't finished when s4 completes, stop the VM and finish them first. Don't run the pilot on an unamended config.

---

## 2. Insertion when the final 2.5B seed (s4) finishes

As soon as `s4_2.5B_d`'s HF export and H100 evaluation are on the Spark, insert the following at P0, in order:

1. **E1 pass for `s4_2.5B_d`:** core pass, the 4 remaining seed pairs (s4 with s0, s1, s2, s3), so all **10 pairs** at 2.5B are complete; F3; X3.
2. **Final E1 report:** G1(b) with 10 pairs at 2.5B, and every cross-seed table and figure updated. Freeze `reports/E1_metrics.json` (tag the commit `e1-final`).
3. **Final E0 report:** the noise floor at 2.5B with **n = 5** (mean, SD, 95% CI of the SD, range) for every metric; the metric-precision table; the LR-sweep-vs-noise note; the final G0 verdict. Tag the commit `e0-final`.
4. **E2 launch-readiness message to the owner,** in one note:
   - the final noise floor and the E2 promotion threshold it implies;
   - the G1 verdict;
   - λ_ref and the MTP weight;
   - a link to the dated amendment;
   - the pilot result, once the H100 pilot is done;
   - the expected screen schedule.

---

## 3. E4: contextual displacement (probes; no training of the LM)

### 3.1 Question

Does the displacement δ = s − b(x) organize contextual information in a way the contextual state s alone doesn't? Here s is the contextual state and b(x) is the token's context-free state (E1's R6 table).

**Honest framing for the report:** for linear probes, δ is a linear function of s and the token's identity, so it can't carry *new* information beyond [s ; token identity]. E4 therefore tests whether δ is a **better-organized** representation: more linearly accessible, more sample-efficient, less frequency-driven. The pre-registered criteria (3.5) reflect that.

### 3.2 Task families

Check each dataset's license before use and record it in `DECISIONS.md`. If a dataset is unavailable or its license is unclear, substitute an equivalent freely licensed one and log the substitution. If none exists, drop that family and say so.

| Family | Dataset (preferred) | Probe target | Unit |
|---|---|---|---|
| Word sense | WiC (Word-in-Context) | Same sense or not, for a target word in two sentences | Word pair |
| Syntax | Universal Dependencies English EWT | UPOS tag (17 classes); dependency relation (top 20 + other) | Word |
| Coreference | GAP | Does the pronoun refer to candidate A or B (binary per candidate) | Pronoun–candidate pair |
| Discourse | Discovery (discourse markers) | Removed connective between two sentences, top 20 classes | Sentence pair |
| Out-of-context (synthetic) | Built from the eval half of `probe_id` | Was this word swapped in from another document? (balanced; the replacement comes from the same training-frequency decile) | Word |

- **Word → token alignment:** align by character offsets after tokenizing the raw text. A word's representation is its **last** subword token (as in E1). The mean over subwords is a robustness variant.
- **Pair features** (WiC, coreference): `[r₁ ⊙ r₂ ; |r₁ − r₂|]`.
- **Discourse:** the mean representation over the second sentence's tokens.

### 3.3 Representations compared (per layer)

| ID | Features | Role |
|---|---|---|
| S | Centered contextual state (E1's R1) | Main comparison |
| D | Displacement δ = R1(s) − R1(b(x)), same centering transform | The hypothesis |
| B | Context-free state R1(b(x)) alone | Sanity control: must sit near chance on WiC (same word in both sentences) and on out-of-context detection |
| ST | [S ; token embedding e(x)] | Token-identity control |
| Dᶠ | D with log training frequency regressed out of each dimension (fitted on train) | Frequency control |

- **Layers:** 0, 2, 4, 6, 8, 12, 16, 20, 24, 26, 28.
- **Models:** `s0_10B_d` (primary), `s0_2.5B_d`, `s1_2.5B_d` (cross-seed robustness), `s0_init` (untrained control).

### 3.4 Probes and metrics

- **Probes:** linear (logistic or softmax), L2-regularized; regularization chosen on a validation split from {1e-4 … 1e-1}; standardized features.
- **Training sizes:** 100, 1,000, and full (capped at 20,000 examples), for sample efficiency. Fixed seeds; 5 resamples at the small sizes.
- **Metrics:** accuracy or macro-F1 on a held-out test split, with bootstrap 95% CIs. For WiC also the unsupervised cos(r₁, r₂) AUROC.
- **Sanity:** shuffled labels give chance; representation B gives chance on WiC and near chance on out-of-context detection.

### 3.5 G4 criteria (pre-registered: write `docs/prereg/E4.md` before running the probes)

G4 passes if, for `s0_10B_d` at some layer:
- **(a)** D beats S (CI of the difference excludes 0) on **≥ 2 task families** at the 1,000-example training size;
- **(b)** the advantage persists for Dᶠ (frequency-residualized);
- **(c)** D is not beaten by ST (the CI of D − ST includes 0, or favors D).

**Reported, not gating:** full-size results; layer profiles; the cross-seed agreement of the best layer; the gap between `s0_2.5B_d` and `s0_10B_d`.

### 3.6 Add-on: Jacobian token-vs-context share

Using the X5 machinery (one backward pass gives the influence of every earlier embedding):
- **Self-share:** `c(ℓ) = ‖∂h^ℓ_t / ∂e_t‖²_F / Σ_{t′ ≤ t} ‖∂h^ℓ_t / ∂e_{t′}‖²_F`, i.e. how much of a state's sensitivity comes from its own token vs all context.
- **Report:** per layer, for `s0_10B_d` and `s0_2.5B_d`; and the per-token Spearman correlation of c with ‖δ‖ / ‖s‖ on 2,000 tokens. Is displacement large where context dominates?

### 3.7 Outputs

`reports/E4_displacement.md` (question, datasets and licenses, method, results per family, G4 verdict, Jacobian share, limitations); `reports/E4_metrics.json`; figures `E4_probe_by_layer_{family}.png`, `E4_sample_efficiency.png`, `E4_self_share_by_layer.png`.

---

## 4. E7: energy reranking (proposal model fixed; small training on the Spark)

### 4.1 Question

Can an energy model, trained to tell the true continuation from plausible negatives, rank candidates better than the proposal model's own log-probability? Do trajectory features help beyond a plain classifier? This is the blueprint's E7; its gate is G6.

**Platform:** all E7 variants train and evaluate on the Spark. Every comparison stays within one platform, so this doesn't conflict with the H100-only rule for comparisons against the baselines.

### 4.2 Phase A: data (P1)

**Proposal model:** `s0_10B_d`, unchanged.

**Contexts:** prefixes of **256 tokens**, followed by a candidate **block of 16 tokens**. Contexts must be **unseen by the proposal model**:
- **Fresh pool:** smollm-corpus documents (FineWeb-Edu-dedup and Cosmopedia-v2) from parquet files *not* selected into the training stream, filtered against the training stream with the existing 13-gram check (drop any document with > 10% 13-gram overlap).
- **Splits** (document-disjoint): train 30,000 contexts, val 3,000, test 5,000 from the fresh pool; an **out-of-distribution test** of 2,000 contexts from `val_web_raw`.

**Candidates per context:**

| Type | Construction |
|---|---|
| Gold | The true next 16 tokens (positive) |
| T1 random | 16 tokens from a random other document |
| T2 in-batch | 16 tokens from another context in the same split with a similar local token distribution |
| T3 similar document | 16 tokens from the nearest-neighbor document (cosine of mean layer-24 states) |
| T4 proposal samples | 8 samples from `s0_10B_d` (temperature 1.0, top-p 0.95) |
| T5 same document, wrong place | The 16 tokens ~200 tokens later in the same document: fluent and topical, but in the wrong place |
| T6 entity/number swap | Gold with one number replaced by another number from the same document, or one capitalized multi-letter name (not sentence-initial) replaced by another from the same document. Skip the context if neither exists |

- **Deferred** blueprint negative types, recorded with reasons in the report: wrong-question answers (needs QA data), partially supported claims (needs annotation), adversarial candidates (needs the E8 machinery), labeled alternative valid continuations (needs paraphrase generation or annotation).
- **Held-out generator for transfer tests:** 4 samples per test context from `s1_5B_d` (a different seed and size), never used in training.

**Phase A checks:**
- No negative equals the gold.
- T6 really changes the text, and exactly one span.
- All candidates are exactly 16 tokens.
- Splits are document-disjoint.
- The 13-gram filter is applied.
- Candidate counts per type are reported.

**Report:** `reports/E7_phaseA_data.md`: pool construction, filter statistics, examples of each type (5 each), the proposal model's log-probability distribution per type.

### 4.3 Phase B: energy models (P2; starts after the phase A report and `docs/prereg/E7.md` are committed)

| Variant | Score | Training |
|---|---|---|
| **V0** proposal log-probability | Sum and mean of `log p(candidate | context)` under `s0_10B_d` | None |
| **V1** classifier control | Energy head (2-layer MLP) on the final hidden state at the candidate's last token, from a **copy** of `s0_10B_d` with layers 21–28 trainable and layers 1–20 frozen | InfoNCE over each context's candidate set (gold vs negatives), 2 epochs |
| **V2** trajectory-aware | V1 plus trajectory features of the candidate block, all computed with the baseline's own states (no E2 dependency): mean and variance of the projected states z (E2's fixed P on centered, RMS-normed layer-24 states); speed statistics; **field residual** `Σ_t ‖z_{t+1} − A₁ z_t‖` under X3's layer-24 operator A₁; boundary compatibility cos(z of the last context token, z of the first candidate token) | Same as V1, same budget |
| **V3** combined | `−E + α · log p`, with α tuned on val (blueprint §6.5) | None beyond V1/V2 |

- **Training mixture:** each context's candidate set holds the gold plus 7 negatives drawn from types T1–T5. **T6 is held out of training** to test transfer.
- If the E2 screen later promotes a variant, add a V2′ using E2's predictor heads as the field. Not part of this task.

**Metrics:**
- Ranking accuracy (gold ranked first) and MRR on test and OOD test.
- AUROC per negative type, **including the held-out type T6** and the **held-out generator** (`s1_5B_d` samples).
- Energy margin distributions per type.
- Calibration of energies per type.
- **Reranking proxy:** for each test context, pick the best of the 8 proposal samples by each score. Measure the log-likelihood of the *following* gold tokens (the next 32 after the block) under `s0_10B_d`, conditioned on the context plus the selected block. Does a better-chosen block make the true future more likely? This is a proxy for global compatibility, and the report must say so.
- **Compute accounting:** scorer FLOPs per candidate vs the proposal's FLOPs; quality gain per added FLOP.

### 4.4 G6 criteria (pre-registered in `docs/prereg/E7.md`)

G6 passes if V2 beats **both V0 and V1** on ranking accuracy (CI of the difference excludes 0) on:
- (i) the held-out negative type T6;
- (ii) the held-out generator set;

and on at least one of (i)/(ii) also on the OOD test.

**Reported, not gating:** the reranking proxy; V3 vs V2; compute-normalized gains.

**Interpretation rule:** if V1 ≈ V2 and both beat V0, an energy head is useful but the trajectory features add nothing at this stage. Report that; it's still informative for E8.

### 4.5 Tests

Phase A integrity (4.2); the InfoNCE loss on a toy set with a known optimum; the frozen layers stay frozen (parameter hashes); the proposal model is untouched (fingerprint before and after); the trajectory features match E2's projection code exactly (the same function, imported).

### 4.6 Outputs

`reports/E7_phaseA_data.md`, `reports/E7_energy.md`, `reports/E7_metrics.json`; figures `E7_auroc_by_type.png`, `E7_margins.png`, `E7_rerank_proxy.png`.

---

## 5. R1: weight-space head reading

### 5.1 Question

Can an LLM agent, reading **only the weights**, identify what the model's heads do? That covers the 56 attention heads' functions, and the 168 DeltaNet heads ranked by memory length. Ground truth comes from activations, which the reader never sees.

### 5.2 Ground truth (P1, computed by you, then sealed)

**Subjects:** `s0_10B_d` (primary), `s0_2.5B_d` (secondary).

**Attention heads (7 layers × 8):**
- **Induction score:** 200 sequences of 50 random tokens repeated twice. The mean attention from each second-half position to the position right after that token's first occurrence.
- **Previous-token score:** mean attention to t − 1 on `probe_id` text.
- **Sink score:** mean attention to position 0 on `probe_id` text.
- **Gate activity:** mean sigmoid output-gate value on `probe_id` text.

**Classes** (pre-registered, first rule that matches):
1. inactive (gate mean < 0.05)
2. induction (induction score ≥ 0.3)
3. previous-token (previous-token score ≥ 0.4)
4. sink (sink score ≥ 0.5)
5. other

The continuous scores are kept too, so results don't hinge on the thresholds.

**DeltaNet heads (21 layers × 8):** the median half-life from X4 (censored values handled as in X4). The target is the ranking.

**Sealing:** write the ground truth to `r1_truth/` with a SHA-256 manifest. Commit only the manifest hash until scoring.

### 5.3 Reader workspace (P1)

Build `r1_reader/`, a self-contained directory containing **only:**
- the subject's weights (safetensors), config and tokenizer;
- a **weights-only toolkit**, documented:
  - per-tensor statistics and SVD;
  - QK and OV circuit products per head through the (tied) embedding matrix, with top token pairs;
  - RoPE-aware QK frequency analysis;
  - gate weight statistics;
  - DeltaNet static gate parameters (`A_log`, `dt_bias`) and the conv kernels;
  - the norms of each layer's contribution to the residual stream;
- a forward-pass tool that enforces a counter (condition B only);
- the task statement: classify each attention head into the 5 classes with a confidence; rank the DeltaNet heads by memory length; give a short rationale per head.

**It must not contain:** reports, ground truth, X4 results, E1 outputs, repo history, or probe data.

**Check:** an automated scan of the directory for any forbidden file names and content hashes. The scan result is part of the R1 report.

### 5.4 Baselines (computed by you)

- **Attention:** random assignment with the class proportions from ground truth; majority class.
- **DeltaNet:** the **one-line heuristic**: rank by the static decay implied by `A_log` and `dt_bias` alone. The reader must beat this to show added value.

### 5.5 Blind reader session (P2): **owner approval needed**

- The reader is a **separate agent session** with access to `r1_reader/` only. Preferably the owner starts it. If you run it as a subagent, document how access was restricted.
- **Conditions:**
  - A: weights only, no forward passes;
  - B: weights plus up to 50 forward passes on inputs the reader chooses.
- **Budget:** the owner sets a wall-clock or token cap per condition. Log every tool call and the total usage.
- **Scoring (by you, after both conditions):**
  - **Attention:** per-class precision and recall, macro-F1, Cohen's κ against the ground truth, induction-head precision and recall.
  - **DeltaNet:** Spearman correlation with the median half-lives.
  - Each against its baselines.

### 5.6 Pre-registered success (`docs/prereg/R1.md`; thresholds are starting points, fixed before the reader runs)

- **Attention:** induction-head precision ≥ 0.8 **and** recall ≥ 0.8, and macro-F1 above the majority baseline by ≥ 0.2.
- **DeltaNet:** Spearman ≥ 0.6 **and** at least 0.1 above the one-line heuristic.
- Report conditions A and B separately.

### 5.7 Outputs

`reports/R1_head_reading.md` (ground-truth method, blindness protocol and scan result, reader transcripts summary, scores vs baselines, verdict per condition); `reports/R1_metrics.json`; figures `R1_attention_confusion.png`, `R1_deltanet_rank_scatter.png`.

---

## 6. Stop and report (in addition to the earlier TASKs)

1. Jobs 1–3 (the E2 critical path) can't be finished before s4 completes. Stop the VM after s4's evaluation, and report.
2. Calibration gives a very different r for the final design than the earlier estimates (outside 0.01–0.2). Report before setting λ_ref.
3. A dataset needed for E4 or E7 is unavailable or unclearly licensed, with no substitute.
4. The fresh pool for E7 can't supply enough unseen contexts after filtering.
5. Any proposal-model or subject-model fingerprint changes during E4, E7 or R1.
6. The R1 workspace scan finds a forbidden file. Don't start the reader.
7. A background stage runs past ~1 hour, so a P0 job would wait longer. Split it.

---

## 7. Deliverables

| # | Deliverable |
|---|---|
| E2C | E2 code per the decisions file §2, with tests; calibrated λ_ref and MTP weight; the dated pre-registration amendment; regenerated configs and queue |
| E1F | E1 passes for s3 and s4; final E1 report (10 pairs at 2.5B), tagged `e1-final` |
| E0F | Final E0 report (n = 5 at 2.5B), tagged `e0-final` |
| RDY | The E2 launch-readiness message to the owner |
| E4 | `docs/prereg/E4.md` (before probes), E4 report, metrics, figures |
| E7 | `docs/prereg/E7.md` (before phase B), phase A data report, E7 report, metrics, figures |
| R1 | `docs/prereg/R1.md` (before the reader), sealed ground truth, reader workspace with scan, baselines; after the owner-approved reader session, the scored report |
| DL | `DECISIONS.md` entries: dataset choices and licenses, alignment rules, negative construction details, energy-head settings, reader access restrictions |
