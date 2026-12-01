# TASK: Seeds 1–4 (P6, option C), final E0 report, and the E1 geometry audit

**Audience:** the Claude coding agent working in this repository.
**Owner:** the user. Questions and stop-reports go to the owner.
**Context:** a follow-up to `docs/TASK_baseline_E1.md` (the "base TASK"), written after reviewing `status_2026-12-02.md`.
**This document supersedes** base TASK §11 (E1) and **amends** §5.1 (seeds), §6 (P6), §8 (evaluation, G0) and §12 (stop conditions), as listed in section 1. Everything else in the base TASK stays in force: frozen recipe, ground rules, decision log, tests.

---

## 0. Summary of what to do

1. **Housekeeping before launch** (section 2): Nebius auth, git remote, commit and tag, freeze the environment, val_fwe_clean, cleanup.
2. **P6, option C, on the single VM `tcelm-a`** (section 3): seeds 1–2 to the decayed 2.5B and 5B models; seeds 3–4 to the decayed 2.5B model only. All five 2.5B seeds come first. Every decayed model is evaluated on the H100 inside the queue.
3. **Final E0 report** (section 4): the noise floor at 2.5B (5 seeds) and 5B (3 seeds), and the G0 verdict with the amended criteria.
4. **E1 geometry audit** on the Spark (sections 5–11): start now with seed 0 and add the cross-seed parts as seeds finish. End with the G1 verdict and a concrete E2 design recommendation.

**Not in scope:** implementing E2, extending seeds 1–2 to 10B (reserved, section 3.6), any recipe or environment change, any other experiment.

---

## 1. Decisions and amendments

### 1.1 Decisions for this phase

| # | Topic | Decision |
|---|---|---|
| 1 | Seeds (P6) | **Option C:** seeds 1–2 → decayed 2.5B and 5B; seeds 3–4 → decayed 2.5B only. Seed 0 stays the only 10B baseline. Everything runs sequentially on `tcelm-a` |
| 2 | G0(d) | **Passed.** The SmolLM2 check's purpose was validating the eval pipeline. The loader check, the 1e-5 parity check and the SmolLM2-135M model-card agreement do that. The base TASK's expectation that both references would beat the baseline was miscalibrated. Don't run the EOS-prefix variant |
| 3 | E1 timing | Start E1 now on the Spark with seed 0, alongside P6 |
| 4 | Stable-phase evaluation | **Dropped** (amends base TASK §8.1). The in-training `*_small` curves cover it. The stable-phase exports are still needed for E1 |
| 5 | LR | 4e-3 for all seeds and, by default, for all E2 variants |
| 6 | Cleanup | Delete the LR-sweep checkpoints (~85 GB) on `tcelm-fs` **after a one-line confirmation from the owner** and after checking that every sweep metric and record is in `reports/`. Seed 0: keep the full checkpoints at steps 1,907, 3,815, 7,629 and 9,537; delete the rolling copies |
| 7 | Environment | The venv is accepted (D-001). **Freeze it** (section 2.3). No package changes until E2 is finished |
| 8 | Eval platform | All decayed models, including seed 0's, are evaluated on the H100 for the E0 tables. The Spark numbers are kept as a cross-platform check |

### 1.2 Amendments to the base TASK

| Base TASK section | Change |
|---|---|
| §5.1 Seeds | `init_seed` ∈ {0, 1, 2, 3, 4}. Seeds 1–2: 2.5B and 5B decay branches only. Seeds 3–4: 2.5B branch only. Their stable-phase runs ("trunks") use the unchanged 10B config, with a hard stop that doesn't alter the schedule |
| §6 P6 | Replaced by section 3 of this document |
| §8.1 | Stable-phase 1B checkpoints: no full-size evaluation. New evaluation set `val_fwe_clean` (section 2.5) |
| §8.2 G0 | Criteria (b), (c) and (d) amended (section 4.2) |
| §11 E1 | Replaced by sections 5–11 of this document |
| §12 Stop conditions | Extended by section 12 of this document |

---

## 2. Housekeeping (before the P6 launch)

### 2.1 Nebius auth
Set up non-expiring authentication for the watchdog and queue tooling (e.g. a service account with the minimal VM start/stop/read permissions). The queue runs ~2.2 days, so the ~12-hour browser login *will* expire mid-run. If you can't set this up yourself, tell the owner exactly what's needed (IAM role, commands) and wait. If it isn't possible at all, tell the owner the re-login times the run will need before launching.

### 2.2 Git
- Commit the uncommitted eval changes (`src/tcelm/eval/run.py`, `scripts/eval_e0.sh`, `scripts/eval_e0_summary.py`) and the results produced so far. Tag the commit `e0-seed0-complete`.
- Every E0 and E1 output file records the git commit it was produced with.
- Add a private remote. Ask the owner for the URL. Until one exists, after every significant commit write a `git bundle` of all branches to `tcelm-fs` and to a second disk on the Spark.

### 2.3 Freeze the environment
- Write `env/requirements.lock.{aarch64,x86_64}` (`pip freeze` with hashes where available), Python, CUDA, driver and Triton versions, the fla commit, and the PyTorch build string, for both the Spark venv and the H100 venv. Commit them.
- Record the environment fingerprint in every run and eval record, as already done for runs.
- No upgrades or new compiled packages until E2 is finished. Pure-Python analysis libraries for E1 (e.g. scikit-learn, matplotlib, scipy) may be added to the Spark venv **only**, never to the training venv used on the H100. Pin them and record them in `DECISIONS.md`.

### 2.4 Cost records
Add the actual spot price per GPU-hour to the run records for seed 0 and the LR sweep (from the billing console via the owner if the CLI can't read it). Record it for every P6 job.

### 2.5 `val_fwe_clean`
- From `val_fwe`, remove every document whose token 13-gram overlap with the training stream exceeds **50%** (the analysis already in `reports/ngram_overlap.json`).
- Write it to `data/val/val_fwe_clean/` with its own manifest entry: document count, token count, removed document IDs, and the threshold used.
- It's an **evaluation-only** set. The in-training validation sets stay unchanged, so curves stay comparable with seed 0.

### 2.6 README
Update the README status section to the current state.

---

## 3. P6: seeds 1–4 on `tcelm-a`

### 3.1 Run design

- **Trunks** use the unchanged base config (`total_steps = 9,537`, WSD with 500 warmup steps, decay from step 7,630), with `init_seed = k` and the same `data_seed` as seed 0. Add a `stop_at_step` option that stops cleanly with a full checkpoint **without changing the LR schedule or any other computation**. Before launch, verify that the LR at steps 1, 500, 1,907 and 3,815 matches seed 0's logged values exactly.
- **Permanent full checkpoints** (model, optimizer, scheduler, RNG, data position) at step **1,907** for every seed, and at step **3,815** for seeds 1–2. They're needed for the branches and a possible later extension to 10B.
- **Decay branches:** use exactly the seed-0 branch configs, with `init_seed` swapped:
  - d2.5B: from step 1,907, 477 decay steps → step 2,384
  - d5B: from step 3,815, 954 decay steps → step 4,769
- Validation during training as in seed 0 (every 250 steps on the three `*_small` sets).

### 3.2 Queue order (2.5B results first)

| Job | Content | Est. wall-clock |
|---|---|---|
| 0 | (a) HF exports from seed 0's full checkpoints at steps 1,907, 3,815 and 7,629, if no exports at exactly those steps exist. (b) Re-evaluate seed 0's d2.5B, d5B and 10B on the H100 (suite in 3.4). (c) Start syncing seed 0's stable-phase exports and the (a) exports to the Spark, in the background | ~2 h |
| 1 | s1 trunk, steps 1 → 1,907 | ~5.8 h |
| 2 | s1 d2.5B, then export and eval | ~2.3 h |
| 3–4 | s2: same as jobs 1–2 | ~8.1 h |
| 5–6 | s3: same | ~8.1 h |
| 7–8 | s4: same | ~8.1 h |
| — | **Milestone: 5 seeds at 2.5B** (~34 h after launch) | |
| 9 | s1 trunk resume, 1,907 → 3,815 | ~5.8 h |
| 10 | s1 d5B, then export and eval | ~3.7 h |
| 11–12 | s2: same as jobs 9–10 | ~9.5 h |
| — | **Milestone: 3 seeds at 5B** (~53 h after launch) | |

**Budget:** ~54 GPU-hours. The owner authorizes up to **65 GPU-hours** on `tcelm-a` for this queue, including preemption overhead. Report before exceeding that, and before using any second VM.

### 3.3 Checks per seed

- **Same data:** the hash of the first global batch is identical to seed 0's. Seeds differ in initialization only.
- **Different initialization:** the parameter hash at step 0 differs from seed 0's.
- **Exact branch resume:** each branch's first step reproduces the trunk's loss at that step exactly (as for seed 0).
- **Trunk resume** (jobs 9 and 11): on resume, step counter, LR value, data position and an optimizer-state hash match the checkpoint. Log them.
- **Stability:** the same monitoring and stop rules as seed 0.

### 3.4 Eval suite per decayed model (on the H100, inside the queue)

1. BF16 HF export (as for seed 0). Loader check against the trainer's last validation loss.
2. Per-document validation, full size: `val_fwe`, `val_fwe_clean`, `val_cosmo`, `val_web_raw`. Nats/token and bits per byte.
3. Packed full-size validation on the same four sets.
4. Loss by training-frequency decile on `val_fwe`; ECE on `val_fwe_small`; the `val_long` loss-by-position curve at 4k.
5. Benchmarks: lm-evaluation-harness 0.4.13, the same 8 tasks and settings as seed 0, with per-task standard errors.
6. Copy all outputs to the Spark under `reports/eval/s{k}/`, and record the git commit and environment fingerprint in each.

**Cross-platform check (job 0):** seed 0's H100 numbers vs. its Spark numbers. Tolerances: per-document loss within 2e-4 nats; benchmark accuracies within 0.003. If either is exceeded, report it, but carry on: the E0 tables use H100 numbers throughout.

### 3.5 After the queue

- Stop the VM. Leave `tcelm-fs` in place.
- Commit the run records under `reports/baseline_s{1..4}/`.
- On `tcelm-fs`, keep: the permanent checkpoints from 3.1, all decayed HF exports, and the run directories. Delete the rolling checkpoints.

### 3.6 Reserved (don't run)

Extending seeds 1–2 to 10B (trunk 3,815 → 9,537, decay from 7,630) is reserved for E2 confirmation and needs separate approval. Make sure the checkpoints from 3.1 allow it.

---

## 4. Final E0 report

### 4.1 Contents (amends base TASK §8.2)

Update `reports/E0_baseline.md` in two passes: after the 2.5B milestone, then after the 5B milestone.

- **Main table:** for each seed and each decayed model, per-document bits per byte and nats on the four validation sets, the 8 benchmarks, and the benchmark mean.
- **Noise floor**, per metric:
  - At 2.5B (n=5) and 5B (n=3): mean, sample standard deviation (n−1), 95% confidence interval for the standard deviation (chi-square), and range.
  - At 10B, state explicitly that only seed 0 exists, and give the 5B spread as the working estimate for 10B.
- **Precision of each metric:** for each benchmark, compare the seed spread with the benchmark's own standard error. Say which metrics can and can't resolve differences of 2× the seed spread. That determines which metrics E2 uses.
- **Sweep vs. noise:** is the LR sweep's 0.004 gap between 8e-3 and 4e-3 inside the 2.5B seed spread? (The sweep was at 1B; state the caveat.)
- Everything already in the seed-0 draft (curves, frequency deciles, ECE, val_long, instabilities, compute and cost), extended to all seeds where applicable.

### 4.2 G0, amended

Pass if:
- **(a)** All runs completed without unresolved instability. (Unchanged.)
- **(b)** For every seed, the decayed loss on all four validation sets decreases from 2.5B → 5B (seeds 0–2), and from 5B → 10B (seed 0).
- **(c)** The 5B seed standard deviation of per-document `val_fwe_clean` bits per byte is below **25%** of both the mean 2.5B → 5B gain (seeds 0–2) and seed 0's 5B → 10B gain.
- **(d)** Passed (decision 2).

If any criterion fails, state which one, the likely cause and a proposed fix.

---

## 5. E1: question and outcome

**Question:** Can a stable, non-degenerate trajectory space be defined on this baseline's hidden states? Which layers and training-free projections retain predictive information while suppressing token-level artifacts?

**Outcome:**
- The G1 verdict (section 10).
- A concrete design recommendation for E2 (section 11): target layer(s), predictor input layer, projection type and dimension, normalization, horizons, artifact controls, self-target vs. EMA, and what to monitor for collapse.

The E1 results also feed later experiments: E4 (contextual displacement) and the weight-reading experiments use the same code and caches.

---

## 6. E1 inputs

### 6.1 Models

Model IDs used everywhere: `s{seed}_{tokens}_{phase}`, where phase is `d` (decayed), `s` (stable phase) or `m` (mid-decay).

| Group | Models | Used for |
|---|---|---|
| Decayed | `s0_2.5B_d`, `s0_5B_d`, `s0_10B_d`; `s1_2.5B_d`, `s1_5B_d`; `s2_2.5B_d`, `s2_5B_d`; `s3_2.5B_d`; `s4_2.5B_d` | All metrics; cross-seed comparisons at 2.5B (5 seeds) and 5B (3 seeds) |
| Stable phase, seed 0 | The existing exports every ~1B tokens. Label each with its exact step and LR phase: steps ≤ 7,629 are `s`; any export after step 7,629 is mid-decay (`m`, e.g. the "9B" export). Plus exports at exactly steps 1,907, 3,815, 7,629 (job 0) | Checkpoint stability; effect of the LR decay |
| Control | `s0_init`: seed 0's initialization (step 0, built from the config and `init_seed = 0`, bit-identical to the run's step-0 parameters; verify with the hash) | Untrained-network baseline for every metric |

**Decay-effect pairs** (stable branch point → decayed): `s0_2.0B_s` (step 1,907) → `s0_2.5B_d`; `s0_4.0B_s` (step 3,815) → `s0_5B_d`; `s0_8.0B_s` (step 7,629) → `s0_10B_d`.

### 6.2 Probe sets

| Set | Construction | Size |
|---|---|---|
| `probe_id` | The existing `probe_docs` (fwe/cosmo, 50/50), **minus** documents with > 50% 13-gram overlap with training, topped up to 2,000 from the same validation pools under the same filter and 50/50 balance. First 512 tokens of each document | 2,000 docs, 1,024,000 tokens |
| `probe_ood` | 1,000 documents from `val_web_raw` with ≥ 512 tokens, same overlap filter, first 512 tokens | 1,000 docs, 512,000 tokens |
| `probe_fmt` | 200 documents from `probe_id`, each with 4 harmless variants (section 7.5) | 200 × 5 versions |

- **Document-level splits of `probe_id`,** fixed by `e1_seed`, recorded in the manifest:
  - **fit / eval** (50/50) for PCA, whitening and means
  - **probe-train / probe-val / probe-test** (60/15/25) for probes
- `probe_ood` is used for evaluation only. Nothing is fitted on it.
- **Running documents:** each document is its own sequence starting at position 0, with no EOS before it and no packing. That matches training-time document masking and position restarts (D-007).

### 6.3 Layers

States are taken from the residual stream:
- Index 0 is the embedding output.
- Indices 1–28 are the outputs of decoder layers 1–28, before the final norm.
- Layer types: attention layers are 4, 8, 12, 16, 20, 24 and 28; all others are DeltaNet layers.

**Every per-layer result is also summarized separately for DeltaNet-output and attention-output layers.**

---

## 7. E1 measurements

Unless stated otherwise:
- Metrics are computed on the `probe_id` **eval** half, over positions t ≥ 1.
- Each is reported per model × layer × representation.
- Statistics accumulate in FP32; covariances and eigendecompositions in FP64.
- **Uncertainty:** 95% bootstrap confidence intervals over documents (1,000 resamples) for every headline number.

### 7.1 Representations (training-free, fitted on the fit half)

| ID | Representation | Dimension |
|---|---|---|
| R0 | Raw states | 1,024 |
| R1 | Mean-centered | 1,024 |
| R2-k | PCA, k ∈ {128, 256, 512} | k |
| R3 | ZCA-whitened: `W = U (Λ + εI)^(-1/2) Uᵀ`, with ε = 1e-3 × the mean eigenvalue | 1,024 |
| R4 | Whitened PCA-256 (PCA-256, then each component scaled to unit variance) | 256 |
| R5 | Random Gaussian projection of R1 to 256 dimensions, fixed seed (control) | 256 |
| R6 | **Context-free baseline** `b_ℓ(w)`: the layer-ℓ state when the model runs on the single-token sequence `[w]` at position 0, computed for all 49,152 tokens. Because positions restart and documents are masked, this equals "w as the first token of a document", which is in-distribution. Representations R1–R4 are applied to `b` with the same fitted transform | — |

### 7.2 Degeneracy (representations R0, R1, R3, R2-256, R4)

- **Per-dimension variance:** median and percentiles. "Outlier dimensions": variance > 100× the median. Report the count and their indices, and track whether the same indices recur across layers, seeds and checkpoints.
- **Mean-direction share:** ‖mean‖ / mean‖h‖ (R0 only).
- **Spectrum:** eigenvalues of the covariance on a log-log plot; variance share of the top-1 and top-10 components.
- **Effective rank** (Roy & Vetterli 2007): `erank = exp(−Σ pᵢ log pᵢ)` with `pᵢ = σᵢ / Σσⱼ` (singular values of the centered n × d matrix). Report erank / d.
- **Participation ratio:** `PR = (Σλᵢ)² / Σλᵢ²` (covariance eigenvalues). Report PR / d.
- **Anisotropy:** mean cosine similarity of 100,000 random position pairs from *different* documents (R0 and R1).
- **Norm vs. position:** mean ‖h_t‖ per position bucket {0, 1, 2–3, 4–7, …, 256–511} (R0).
- Repeat erank, PR and anisotropy on `probe_ood`.

### 7.3 Contextuality and displacement

- **Self-similarity** (Ethayarajh 2019):
  - Token types with ≥ 20 occurrences in the eval half: 50 types per frequency decile (by training frequency), 20 occurrences each, from different documents where possible.
  - SelfSim = mean pairwise cosine among a type's occurrences, minus the anisotropy baseline.
  - Report per layer, overall and per decile.
- **Within- vs. across-document similarity:** mean cosine of each state to its own document's mean vs. to other documents' means.
- **Token-identity share of state variance:** η² = variance of per-type mean states / total variance (types with ≥ 5 occurrences). How much of a state is just "which token this is".
- **Displacement** `δ_t = s_t − b(x_t)` (R1 and R3):
  - distribution of ‖δ‖ / ‖s‖
  - cos(s_t, b(x_t))
  - Spearman correlation of ‖δ‖ with log training frequency
  - per layer, plus the token-identity share of δ's variance (η² as above)

  This prepares E4. Report only; it isn't part of the gate.

### 7.4 Stability

- **Cross-seed** (every seed pair: 10 pairs at 2.5B, 3 at 5B), per layer, on a fixed **anchor sample** of 50,000 positions drawn once from the eval half and used for every model:
  - **Linear CKA** (Kornblith et al. 2019) on centered features.
  - **Orthogonal Procrustes:** center each model's states and scale them to unit Frobenius norm. Fit the rotation `R = argmin ‖XR − Y‖_F` (via the SVD of `XᵀY`) on 25,000 anchors. Report the normalized residual `‖XR − Y‖²_F` (range 0–2) on the other 25,000.
  - **Linear regression R²** (ridge, unconstrained) on the same split, as an upper bound.
  - **10-nearest-neighbor overlap:** for 2,000 query positions, the overlap of their cosine 10-NN sets within the anchors, between the two models.
  - **Layer × layer CKA heatmap** for `s0_2.5B_d` vs. `s1_2.5B_d`: do layers correspond diagonally?
- **Across checkpoints (seed 0):** the same measures between consecutive checkpoints (`init` → stable 1B … 8B → mid-decay → `10B_d`), and from each checkpoint to `s0_10B_d`.
- **Effect of the LR decay:** the same measures for the three decay-effect pairs (section 6.1). Report how much the decay changes the geometry compared with the same number of steps of stable training (use the adjacent stable checkpoints as the reference).
- **Controls:** CKA against `s0_init`, and CKA/Procrustes between a model and a random orthogonal rotation of itself (must be ≈ 1 and ≈ 0).

### 7.5 Velocity artifacts

Velocity `v_t = s_t − s_{t−1}` for t ≥ 1, within documents, on R1, R3, R2-256 and R4.

- **Artifact features of each position:**
  - is_punctuation(x_t): the token decodes to punctuation and/or whitespace only
  - log training frequency of x_t and of x_{t−1}
  - log(1 + t)
  - word_start(x_t): a leading-space or post-newline token, from the tokenizer's byte-level markers
  - contains_newline(x_t); is_digit(x_t); byte length of x_t
  - distance to the previous and the next sentence boundary (a token containing `.`, `?` or `!` followed by whitespace or a newline)
  - is_punctuation(x_{t−1})
- **Regression of speed on artifacts:**
  - OLS of ‖v_t‖ and of log‖v_t‖ on all features. Report R² on held-out documents.
  - A gradient-boosted-tree regressor on the same features, as a nonlinear upper bound.
  - Per-feature Spearman correlations.
- **Token-identity share of velocity variance:** η² of v_t by the type of x_t (types with ≥ 5 occurrences), and by the pair (x_{t−1}, x_t) for pairs with ≥ 5 occurrences.
- **Curvature:** the angle between v_t and v_{t+1}. Report its distribution at sentence boundaries, at paragraph boundaries (newline tokens) and inside sentences.
- **Speed profile:** mean ‖v_t‖ per layer, for each layer type.
- Report how centering, whitening and PCA change the R² and η² values (blueprint §3.2.4).

### 7.6 Formatting robustness

- Four variants per `probe_fmt` document, each applied alone:
  - **V1:** a single newline between paragraphs becomes a double newline
  - **V2:** straight quotes become curly quotes (" → “ ”, ' → ’)
  - **V3:** one space after sentence-ending punctuation becomes two
  - **V4:** a trailing space at the end of every line
- **Alignment:** tokenize original and variant, split both into whitespace-normalized words, and map each word to its **last** token in each version. Words must match exactly after normalization; drop unmatched words and count them.
- **Measures** at aligned word-final tokens (R1, R3, R4):
  - normalized distance ‖s − s′‖ / mean‖s‖ and cosine
  - the same for velocities between consecutive aligned words
- Report all aligned words, and separately "far" words (≥ 5 words from any edit).
- **Scale reference:** the same distance between aligned positions of two *unrelated* documents.

### 7.7 Predictive content

These probes measure how much information about the future each layer's state already holds. They determine E2's target layer and horizons.

**Data:**
- Positions t with t + 16 < 512 in `probe_id`.
- Sample 120,000 positions from probe-train, 30,000 from probe-val and 50,000 from probe-test.
- Features are standardized (mean and variance from probe-train).
- Transfer test: 50,000 positions from `probe_ood`, using probes trained on `probe_id`.

**Probes** (all linear, L2-regularized; regularization strength chosen on probe-val from {1e-4, 1e-3, 1e-2, 1e-1}; trained on the GPU):

| ID | Target | Model | Metric |
|---|---|---|---|
| F1-k | The exact token at t+k, k ∈ {1, 2, 4, 8, 16}, over the 2,000 most frequent training tokens plus OTHER | Softmax regression | Cross-entropy in nats and top-1 accuracy |
| F2 | Bag of words of tokens t+1 … t+16 (2,000 most frequent tokens) | Multi-label logistic regression | Mean average precision (mAP) and micro-AUROC |
| F3-k | **Linear future-state predictability:** predict the target-layer state at t+k (L2-normalized PCA-256 of the target layer, fitted on the fit half) from the state at t. Inputs: (i) the last layer (28) and (ii) the target layer itself. Target layers ℓ ∈ {4, 8, 12, 14, 16, 18, 20, 22, 24, 26, 28}. k ∈ {1, 2, 4, 8, 16} | Ridge regression | Mean cosine between prediction and target on probe-test |

**Baselines and controls** (all required):
- F1/F2 against the **unigram** baseline (training frequencies).
- **Embedding-only probe:** features = the token embedding of x_t (no context). Defines "context gain" = probe score − embedding-only score.
- The `s0_init` model's features (an untrained-network control).
- A shuffled-label sanity run per probe type, which must land at baseline.
- **F3 copy baseline:** mean cos(target_t, target_{t+k}), i.e. "the future looks like the present". Report F3 **gain** = F3 cosine − copy baseline.

**Models:** `s0_2.5B_d`, `s0_5B_d`, `s0_10B_d`, `s0_init` and `s1_2.5B_d` (to check that the layer choice holds across seeds). F3 at 2.5B for all five seeds if time allows; E2 screening runs at the 2.5B scale.

---

## 8. Implementation

### 8.1 Code layout

```
src/tcelm/analysis/
  extract.py        # hidden-state extraction (hooks from T11), probe-set runners, R6 baseline
  representations.py# R0–R5 fit/apply, saved transforms
  degeneracy.py     # 7.2
  context.py        # 7.3
  stability.py      # 7.4 (CKA, Procrustes, ridge R², kNN overlap)
  velocity.py       # 7.5
  formatting.py     # 7.6 (variants, word alignment)
  probes.py         # 7.7 (F1–F3, controls)
  stats.py          # bootstrap CIs, helpers
configs/e1.yaml     # models, layers, sets, seeds, sample sizes, output paths
scripts/e1_run.sh   # resumable driver, one stage per model, skips completed outputs
scripts/e1_report.py# figures + metrics JSON → report tables
tests/analysis/     # A1–A8 (8.3)
```

### 8.2 Compute and storage on the Spark

- Forward passes in BF16 from the HF exports, using our model code (the loader is checked). All E1 forwards run under `scripts/memguard.sh` with the 75% GPU memory cap (D-024).
- **Prefer streaming:** accumulate means, covariances, velocity scalars and position features while extracting, rather than storing full state tensors.
- **Cache to disk only:**
  - the anchor sample (50,000 positions × 29 layers × 1,024, BF16: ~3 GB per model)
  - the probe positions' features, for the models in 7.7 (~200,000 positions × 29 layers × 1,024, BF16: ~12 GB per model; delete after the probes are done)
  - per-position scalar features (norms, cosines, artifact features)
- Check free disk space before starting. Keep the total cache under **300 GB** or 50% of free space, whichever is smaller. Store it under `analysis_cache/` (not in git), with a manifest of file hashes.
- Order of work:
  1. `s0_10B_d`, `s0_2.5B_d`, `s0_init`
  2. the remaining seed-0 checkpoints
  3. cross-seed parts as P6 delivers models (2.5B milestone, then 5B)

### 8.3 Analysis tests (must pass before any reported number)

| ID | Test | Pass condition |
|---|---|---|
| A1 | Effective rank and PR on synthetic data | Isotropic rank-r data → erank ≈ r and PR ≈ r (within 5%); a known spectrum → the analytic values |
| A2 | Procrustes and CKA | A random orthogonal rotation is recovered (held-out residual < 1e-6 in FP64); CKA = 1 under orthogonal transforms and isotropic scaling; CKA of independent Gaussian features with n = 50k, d = 1,024 is < 0.05 |
| A3 | Extraction hooks | Layer-28 states → final norm → LM head reproduce the model's logits (BF16 tolerance); hooks don't change outputs |
| A4 | Context-free baseline (R6) | `b_ℓ(w)` equals the layer-ℓ state at position 0 of any document starting with w, within BF16 tolerance, for 100 random documents |
| A5 | Probe pipeline | Shuffled labels → baseline score; a synthetic linearly separable task → near-perfect accuracy |
| A6 | Formatting alignment | Identity variant → zero distance and full alignment; hand-built examples for V1–V4 align as expected |
| A7 | Velocity bookkeeping | No velocity spans a document start; t = 0 is excluded |
| A8 | Determinism | Running a stage twice gives identical metrics JSON, given fixed seeds (or within 1e-6, with any source of nondeterminism documented) |

---

## 9. E1 outputs

- `reports/E1_geometry.md`, with these sections:
  1. Summary and verdict
  2. Setup: models, probe sets, filters, representations, git commit, environment
  3. Degeneracy
  4. Contextuality and displacement
  5. Stability: seeds, checkpoints, LR decay
  6. Velocity artifacts
  7. Formatting robustness
  8. Predictive content
  9. G1 verdict
  10. E2 recommendation
  11. Limitations and what E1 can't show
- `reports/E1_metrics.json`: every number behind every table and plot, keyed `model → layer → representation → metric`, plus a `pairs` section for cross-model metrics. Each entry includes its bootstrap confidence interval where applicable.
- `reports/E1_figs/`, with consistent file names, e.g. `erank_by_layer_{model}.png`, `cka_seeds_2.5B.png`, `cka_layer_heatmap_s0_s1.png`, `velocity_R2_by_layer.png`, `probe_F2_by_layer.png`, `F3_gain_heatmap_{model}.png`.
- Write a first version after the seed-0 analysis and the 2.5B cross-seed parts. Finalize after the 5B milestone.

---

## 10. G1 verdict

The thresholds are **fixed in advance.** You may argue in the report for different thresholds, but you must also give the verdict under these.

G1 passes if at least one (layer ℓ, representation r ∈ {R1, R2-k, R3, R4}) meets all of (a)–(d), on `s0_2.5B_d` **and** `s0_10B_d`:

- **(a) Non-degenerate:** erank ≥ 0.25 × dim(r) on both `probe_id` and `probe_ood`.
- **(b) Stable:** mean cross-seed linear CKA ≥ 0.7 at 2.5B (10 pairs) and at 5B (3 pairs). **Or:** the held-out Procrustes residual between seeds is ≤ 0.5, and it changes by ≤ 0.1 between `s0_4.0B_s`, `s0_8.0B_s` and `s0_10B_d`.
- **(c) Not dominated by artifacts:** the held-out OLS R² of ‖v_t‖ on artifact features is < 0.5, **and** the token-identity share η² of velocity variance (by x_t) is < 0.5.
- **(d) Predictive:** the F2 mAP context gain over the embedding-only probe is positive, with the bootstrap 95% confidence interval excluding zero. And for at least two horizons k ≥ 4, the F3 gain over the copy baseline is positive, with the confidence interval excluding zero.

**Reported, not gating:** formatting robustness (median "far" distance as a fraction of the unrelated-document reference) and out-of-distribution transfer of the probes.

If G1 fails, report which criterion failed and whether any (layer, representation) comes close. Don't search for a passing combination beyond the predefined grid.

---

## 11. The E2 recommendation (required content)

E2 adds a multi-horizon future-state prediction loss to pretraining from scratch, screened at the 2.5B scale against the 5-seed baseline. Based on E1's evidence, recommend:

1. **Target layer:** one primary and one alternate. The criterion is the best trade-off between F3 gain (predictable but not trivial) and the stability and artifact metrics. Mention the layer type.
2. **Predictor input:** the last layer or another one, based on F3 inputs (i) vs. (ii).
3. **Projection and dimension:** the learned projection's output dimension (128 / 256 / 512), from erank and the PCA comparison. Normalization: L2 vs. whitening-like (R3/R4 results).
4. **Horizons:** which of {1, 2, 4, 8, 16} carry future-state information beyond the copy baseline. Drop the ones that don't.
5. **Artifact controls:** whether E2 should mask or downweight certain positions (e.g. after punctuation or newlines), or residualize frequency, based on 7.5.
6. **Self-target vs. EMA teacher:** from the stability results across checkpoints during the stable phase. High drift between nearby checkpoints argues for an EMA teacher.
7. **Collapse monitoring:** expected erank and anisotropy ranges for the chosen layer and projection, to use as alarm thresholds during E2.
8. **Confidence:** for each recommendation, say how strong the evidence is and what would change it.

Don't implement anything for E2. The E2 task follows after review of this report.

---

## 12. Stop and report (in addition to base TASK §12)

1. A seed's trunk or branch fails the checks in 3.3 (data hash, branch-resume exactness, trunk-resume state).
2. The cross-platform evaluation check exceeds its tolerance by more than 5× (carry on as specified for smaller deviations, but report them).
3. P6 would exceed 65 GPU-hours, or would need a second VM.
4. Auth or tooling problems that leave the VM unattended or unrestartable for more than 2 hours.
5. The E1 cache would exceed the limit in 8.2, or the Spark shows memory pressure despite the memory guard.
6. Any analysis test (A1–A8) fails and can't be fixed without changing the definitions in this document.
7. Any E1 measurement turns out to need a forward pass in a different precision, or on a model variant not listed in section 6.1.

---

## 13. Deliverables of this phase

| # | Deliverable |
|---|---|
| H1 | Housekeeping done: auth, git remote or bundles, tag, environment freeze, cost records, `val_fwe_clean`, README, cleanup (after confirmation) |
| P6 | Seeds 1–4 per section 3, with records, exports, H100 evals and permanent checkpoints |
| E0 | `reports/E0_baseline.md` final, with the noise floor and the G0 verdict |
| E1 | Code and tests (A1–A8), `reports/E1_geometry.md`, `reports/E1_metrics.json`, `reports/E1_figs/`, the G1 verdict and the E2 recommendation |
| DL | `DECISIONS.md` entries for every choice this document leaves open |
