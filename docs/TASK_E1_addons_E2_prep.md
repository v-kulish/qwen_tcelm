# TASK: E1 dynamics add-ons, Spark work plan, E2 preparation

**Audience:** the Claude coding agent working in this repository.
**Owner:** the user. Questions and stop-reports go to the owner.
**Context:** a follow-up to `docs/TASK_baseline_E1.md` (the "base TASK") and `docs/TASK_E1.md` (the "E1 TASK"). Everything in both stays in force unless this document changes it.
**This document adds:**
- the E1 dynamics and Jacobian add-ons X1–X5 (section 3);
- a work plan for the idle DGX Spark GPU (section 2);
- E2 preparation: code and tests, smoke tests on the Spark, pre-registration documents (section 4);
- a brief scope of E2 and later stages, with the add-ons now decided (section 6).

It **does not authorize** any E2 screening run, any new H100 spending beyond the current P6 cap, or any change to the frozen recipe or environment.

---

## 0. Priorities at a glance

| Priority | Work | Where | When |
|---|---|---|---|
| 0 | Finish anything still running from the seed-0 E1 phase (probes, the F2 redo) | Spark | First, if not done |
| 1 | **E1 add-ons X1–X5 on the seed-0 models** | **Spark, now** | Starts immediately |
| 2 | E1 cross-seed parts as P6 delivers models: s1/s2 at 2.5B now, s1/s2 at 5B, s3/s4 at 2.5B if they run | Spark | As exports land |
| 3 | E2 preparation: code, tests, Spark smoke tests, pre-registration documents | Spark (smoke tests); CPU (code) | Alongside priorities 1–2; GPU jobs queued after them |
| 4 | Optional, **owner approval needed**: a Spark platform-equivalence training run | Spark | Only after priorities 1–3 finish on the GPU |
| — | P6 queue on `tcelm-a` | H100 | Continues in the owner's new order (section 1) |

**Spark GPU rule:** one GPU job at a time, every job under `scripts/memguard.sh` with the 75% memory cap (D-024). Keep a Spark-side job queue (like the VM's), so jobs run back to back without idle gaps.

---

## 1. H100 queue: the owner's new order, and what it changes

### 1.1 Queue order (set by the owner, keep it)

1. s1 → 2.5B (done) · 2. s2 → 2.5B · 3. s1 trunk to 4.0B → 5B · 4. s2 trunk to 4.0B → 5B · 5. s3 → 2.5B · 6. s4 → 2.5B

Jobs 5–6 (s3, s4) can be cut by the owner to save budget. The 65 GPU-hour cap for P6 is unchanged.

### 1.2 Budget checkpoint

When **s1's 5B evaluation finishes**, post a short message to the owner with:
- GPU-hours used so far, and those remaining under the cap
- the 3-seed noise floor at 2.5B: s0, s1, s2 on per-document bits per byte, `val_fwe_clean` and `val_web_raw`, with SD and range
- the expected cost and wall-clock of s3 + s4

That leaves roughly one job's time for the owner to decide. **Default: the queue continues with s3 and s4 unless the owner says to stop.** If they do, stop the VM after s2's 5B evaluation.

### 1.3 Contingency rules, fixed now (before any results)

| Item | If s3/s4 run (n = 5 at 2.5B) | If s3/s4 are cut (n = 3 at 2.5B) |
|---|---|---|
| E0 noise floor at 2.5B | Mean, SD, 95% CI of the SD, range over 5 seeds | Same over 3 seeds; the report states that the CI is wide |
| G1(b) at 2.5B | Mean CKA over 10 seed pairs | Mean CKA over 3 seed pairs; threshold unchanged (≥ 0.7) |
| E2 promotion threshold (section 4.6) | Improvement > 2 × SD | Improvement > max(2 × SD, full range of the 3 seeds) |

G0(c) uses the 5B spread (3 seeds) either way, so it's unaffected.

---

## 2. Spark work plan (start now)

Estimated GPU time on the Spark, in run order:

| Job | Content | Est. time |
|---|---|---|
| S1 | X1 + X2 + X3 feature pass and fits for the 14 seed-0 models plus `s0_init` (section 3) | ~5 h |
| S2 | X4 DeltaNet retention: `s0_init`, `s0_2.5B_d`, `s0_10B_d`, `s1_2.5B_d` | ~1 h |
| S3 | X5 influence curves and depth Jacobians: `s0_init`, `s0_2.0B_s`, `s0_2.5B_d`, `s0_4.0B_s`, `s0_5B_d`, `s0_8.0B_s`, `s0_10B_d` | ~4 h |
| S4 | E1 cross-seed: core pass and pairs for `s1_2.5B_d`, `s2_2.5B_d`; F3 for both; X3 and X4 for `s1_2.5B_d` | ~2 h |
| S5 | E2 smoke tests (section 4.5) | ~3.5 h |
| S6 | Later models as they arrive (s1/s2 at 5B, s3/s4 at 2.5B): core pass, pairs, F3, X3 | ~1 h per model |
| S7 | Optional platform-equivalence run (section 5), only with owner approval | ~3 days |

S1–S4 are the priority. Interleave S6 jobs as models arrive. S5 runs once the S1–S4 GPU work is done, or earlier if a gap opens while waiting for exports.

**Feature caches:** the E1 TASK deleted probe-position features after the probes. For X1–X3, re-extract what's needed. Keep these caches until the E1 report is final (disk limits from the E1 TASK §8.2 still apply).

---

## 3. E1 add-ons X1–X5

All add-ons are **reported, not gating**: G1 stays exactly as pre-registered. X1–X3 feed two new items in the E2 recommendation (section 3.8).

**Coordinate rule:** any claim about symmetry, rotation or "gradient-like" dynamics is made in **whitened coordinates** (R4: whitened PCA-256, fitted on the fit half of `probe_id`). Raw coordinates are reported only as a contrast. A Jacobian's symmetry isn't preserved by non-orthogonal coordinate changes, and raw states are highly anisotropic (E1: mean cosine 0.5–0.8).

### 3.1 X1: future-state information over training

**Question:** is the baseline still learning future-state information between 2.5B and 10B tokens? If yes, an auxiliary loss could speed that up. If it's saturated early, E2 has less room.

- Run **F3 only** (closed-form ridge, the E1 TASK §7.7 definition) on all 14 seed-0 models plus `s0_init`.
- Use the same layers, horizons, inputs, sample sizes and copy baseline as E1.
- **Report:** F3 gain over the copy baseline vs training tokens, per target layer and horizon, with the stable checkpoints and the decayed models marked separately (decay changes loss a lot; separate its effect from more tokens).

### 3.2 X2: causal running-mean baseline

**Question:** how much of the long-range F3 signal is just slowly changing context the model already has?

- **Causal running mean** of the target-layer state: `m_t = γ · m_{t−1} + (1 − γ) · s_t`, starting at the document's first position, with γ ∈ {0.5, 0.8, 0.9, 0.95, 0.98, 0.99}. Pick γ on probe-val, per layer and horizon.
- For each layer and horizon k, report mean cosine on probe-test for four predictors of `s_{t+k}`:
  1. `m_t` itself (running-mean copy)
  2. ridge from `m_t`
  3. ridge from `s_t` (the existing F3)
  4. ridge from `[s_t ; m_t]`
- **Headline:** "F3 gain over running mean" = (3) − max((1), (2)), and the increment (4) − (2): the information in the current state beyond slow context.
- Same coordinates as F3 (L2-normalized PCA-256 targets). Models: `s0_2.5B_d`, `s0_5B_d`, `s0_10B_d`, `s0_init`.

### 3.3 X3: linear dynamics of the F3 operators

**Question:** what does the learned linear dynamics look like: which directions persist, does it rotate, and is it consistent with an energy (gradient) description?

- **Setup:** per layer ℓ, whitened coordinates `z_t = W_ℓ (s_t − μ_ℓ)` (R4, 256 dims, **no L2 normalization**: it is nonlinear). Fit ridge operators `z_{t+k} ≈ A_k z_t` for k ∈ {1, 2, 4, 8, 16}, with no intercept (centered), λ chosen on probe-val. Same layer in and out.
- **Measures, per layer:**
  - **Eigenvalues of A_1:** distribution of |λ|; the fraction with |λ| > 0.9 ("persistent modes"); the fraction with |Im λ| > 0.05 ("rotational modes").
  - **Rotational share** of the velocity Jacobian `J = A_1 − I`: `ρ = ‖(J − Jᵀ)/2‖_F / ‖J‖_F`. 0 = purely symmetric (gradient-like); 1 = purely rotational; ≈ 0.707 for a random Gaussian matrix.
  - **Markov consistency:** `‖A_k − A_1^k‖_F / ‖A_k‖_F` for k = 2, 4, 8, 16. Is the dynamics close to first-order linear, or does it depend on longer history?
  - **Slow-context share:** split F3 (k = 8 and 16) into its projection on the persistent subspace (eigenvectors with |λ| > 0.9) and its complement. Report the share of the F3 gain carried by each.
- **Controls:**
  - (a) Shuffled pairs: `z_t` paired with `z_{t+k}` from a different document. This gives the null ρ and eigenvalue distribution.
  - (b) Random Gaussian matrices of the same size (ρ ≈ 0.707).
  - (c) Raw (unwhitened) coordinates, as a contrast.
  - (d) `s0_init`.
- **Interpretation anchor**, for the report: with whitened inputs, the ridge operator is approximately the lag-k cross-covariance. For a linear-Gaussian (Ornstein–Uhlenbeck-like) process in whitened coordinates, a symmetric lag operator means time-reversible dynamics, which means gradient (potential) dynamics. So ρ measures time-irreversibility, i.e. how far the dynamics are from anything an energy function could produce.
- **Descriptive bands** (pre-registered for EJ, section 6, and previewed here): ρ ≤ 0.35 = gradient-like; 0.35 < ρ < 0.6 = mixed; ρ ≥ 0.6 = rotational. Each band call needs the bootstrap 95% CI to exclude the shuffled control's ρ.
- **Models:** `s0_2.5B_d`, `s0_5B_d`, `s0_10B_d`, `s0_init`; `s1_2.5B_d` for robustness (S4).

### 3.4 X4: DeltaNet exact memory retention

**Question:** how long does each DeltaNet head actually remember, on real text?

- **Exact gates:** compute α_t, β_t, k_t, v_t **exactly as the model and the fla kernel compute them**: the gate parameterization (`A_log`, `dt_bias`, softplus, any scaling), key normalization, the state layout and the multiplication side. Check against the fla source and our T1 naive reference.
- **Key-side transition** per head: `M_t = α_t (I − β_t k_t k_tᵀ)` (d_k = 128, normalized k_t), written in the convention our implementation uses.
- **Retention** of a write made at t0 after n steps: `r(t0, n) = ‖k_{t0}ᵀ M_{t0+1} M_{t0+2} ⋯ M_{t0+n}‖₂`. **Half-life** `n½ = min n` with r < 0.5. If it hasn't happened by the end of the 512-token document, report the censored value as "> n" and count it separately.
- **Decay-only half-life** from `Π α` alone, to separate forgetting (decay) from overwriting (the delta rule).
- **Sampling:** t0 ∈ {16, 64, 128} × 200 documents from `probe_id`, plus 100 from `probe_ood`.
- **Report per head:**
  - median and IQR of n½, and the censored share
  - the distributions of α (as a timescale −1/log α) and β
  - per layer, and trained vs `s0_init`
  - a heatmap of median n½, layer × head

  This is also the ground truth for weight-space experiment R1.

### 3.5 X5: influence-vs-distance curves and depth Jacobians

**Influence curves.** Question: how far back does each layer actually listen, and how does that change with training?

- **Measure:** `I(ℓ, k) = E ‖∂h^ℓ_t / ∂e_{t−k}‖²_F`, normalized by k = 0. Here e is the embedding output (layer-0 state) and h^ℓ_t the layer-ℓ output at position t.
- **Estimator:** for each (document, target position t, layer ℓ), draw R = 8 Rademacher vectors u ∈ R^1024. One backward pass of `uᵀ h^ℓ_t` gives `g_{t′} = ∂(uᵀ h^ℓ_t)/∂e_{t′}` for every t′ ≤ t at once. Then `‖J_{t,t′}‖²_F ≈ mean_r ‖g^{(r)}_{t′}‖²`.
- **Grid:** distances k ∈ {0, 1, 2, 4, 8, 16, 32, 64, 128, 256}; targets t ∈ {256, 384, 511}; 64 documents from the eval half of `probe_id` and 32 from `probe_ood`; all 28 layers.
- **Precision:** BF16 forward and backward with FP32 accumulation. Verify on 4 documents against an FP32 run (normalized curves within 5%).
- **Report:** per layer and layer type, the half-influence distance (the k at which normalized influence falls below 0.5), with full curves in figures. Compare across the 7 checkpoints listed in S3, separating the decay effect from more tokens (2.0B_s vs 2.5B_d, 4.0B_s vs 5B_d, 8.0B_s vs 10B_d).

**Depth Jacobians.** Question: where does the computation happen?

- **Measure:** `D(ℓ) = E ‖(∂h^ℓ_t / ∂h^{ℓ−1}_t − I) u‖ / ‖u‖` for random unit u, perturbing only position t. This is the same-position block: how much the layer transforms its own token's state.
- **Setup:** **FP32** (cast the model), 32 documents × 4 positions × 8 probes, using JVPs.
- **Report:** per layer and layer type, for `s0_2.5B_d` and `s0_10B_d`.

### 3.6 Tests (must pass before reporting X1–X5)

| ID | Test | Pass condition |
|---|---|---|
| J1 | Hutchinson Frobenius estimator | Matches the exact Jacobian norm on a tiny model within 5% with 64 probes |
| J2 | Influence pipeline | On a toy linear recurrence with known decay, the estimated influence curve matches the analytic one within 5% |
| J3 | DeltaNet gate extraction | A naive recurrence driven by the extracted α, β, k, v reproduces the layer's kernel output within T1's tolerances |
| J4 | Rotational share | Symmetric → 0; antisymmetric → 1; random Gaussian 256 × 256 → 0.707 ± 0.02; unchanged under an orthogonal rotation of coordinates; the change under a non-orthogonal transform is documented |
| J5 | Running mean causality | `m_t` depends only on positions ≤ t (perturbing a later token leaves `m_t` unchanged) |
| J6 | Determinism | Re-running X3 on the same cache gives the same operators and ρ (within 1e-6) |

### 3.7 Outputs

- A new section **"12. Dynamics and Jacobians (add-ons)"** in `reports/E1_geometry.md`, with subsections X1–X5, each with its question, method, results, controls and one-paragraph interpretation.
- New keys under `dynamics` in `reports/E1_metrics.json`.
- Figures in `reports/E1_figs/`: `F3_gain_vs_tokens.png`, `F3_vs_running_mean.png`, `A1_eigen_{model}.png`, `rotational_share_by_layer.png`, `deltanet_halflife_heatmap_{model}.png`, `influence_curves_{model}.png`, `depth_jacobian_by_layer.png`.

### 3.8 Two additions to the E2 recommendation (E1 TASK §11)

9. **Slow-context share:** from X2 and X3, how much of the future-state signal at the candidate target layers is slow context, and whether that argues for dropping the long horizons (8, 16) or reweighting them.
10. **Dynamics character:** from X3, the baseline's ρ, persistent-mode fraction and Markov consistency at the candidate layers, and what that implies for the E2 predictor (e.g. whether a single-step predictor rolled forward could replace separate horizon heads).

---

## 4. E2 preparation (code, tests, smoke tests; **no screening runs**)

E2 screening starts only after the owner's go, following the G1 verdict and the E2 recommendation. Until then, build and test everything so the screen is configs plus a queue file.

### 4.1 Components (behind flags, disabled by default)

- **Trajectory projection P:** linear d_model → k, k ∈ {128, 256, 512}, then L2 normalization (switchable). The source layer is set by config, from E1's recommendation.
- **Predictor heads:** one per horizon h ∈ {1, 2, 4, 8, 16}, from the final hidden state. Default a 2-layer MLP (d → d → k, SiLU); the width is set by config so parameter matching is easy.
- **Targets:** the existing `SelfTarget` and `EMATarget` (with EMA decay set by config, and its checkpointing as already implemented).
- **Losses:** `1 − cos(prediction, stop-grad(target))` per horizon, plus a VICReg-style variance/covariance term on the projected states, with the λ(step) schedule from the existing registry (warmup from 0, then a cap).
- **Masks:** `same_doc(k)` excludes every pair crossing a document boundary.
- **Controls:**
  - the existing MTP head (k = 2), and multi-horizon MTP to match the horizons, if it can be built cheaply
  - a parameter-matched extra MLP, sized by the parameter-accounting hook to match the largest E2 variant's added parameters
- **Accounting:** parameters and FLOPs per token for every variant, including EMA teacher forward passes.

### 4.2 Dynamics monitor for E2 runs (the E2 add-on)

Every 250 steps, on a **fixed monitor batch** (the same 64 sequences in every run):
- **Predictor smoothness:** the spectral norm of ∂(prediction)/∂(final hidden state) per horizon, by 10-step power iteration with JVP/VJP pairs.
- **Learned-field dynamics:** fit a ridge operator from the projected state `s_t` to the predicted `ŝ_{t+1}` on the monitor batch, in coordinates whitened by a running covariance of `s`. Log ρ, the persistent-mode fraction, and the top-5 |λ|. This is the same analysis as X3, applied to the learned field, so baseline and E2 numbers are directly comparable.
- **Collapse alarms:** effective rank and participation ratio of the projected states, and their anisotropy. Alarm thresholds come from E1's recommendation (§11 item 7).
- **Gradient ratio:** auxiliary/CE gradient-norm ratio at the shared parameters (the existing hook).
- **Budget:** the monitor costs ≤ 1% of step time. Log to `metrics.jsonl` under `e2_monitor/*`.

### 4.3 Tests

- Unit tests for each component, including: L2 norm and VICReg gradients; the EMA update excluded from the optimizer; mask correctness at document boundaries (no pair crosses one); exact parameter matching for the MLP control.
- **With all E2 flags off,** a step is bit-identical to the baseline: same loss, same parameter count, same data. This extends T10.
- A monitor test on a toy model: the ridge-dynamics ρ of a known linear field is recovered within 0.02.

### 4.4 Configs and queue files (prepared, not launched)

- Configs for screen runs 1–6 (E1 TASK §4, as summarized in section 6 below), with the E1-dependent values left as placeholders (target layer, k, horizons) and filled in once the E2 recommendation is accepted.
- Each run uses the d2.5B protocol: trunk to step 1,907 with a hard stop, then the 477-step decay branch, then the full H100 eval suite.
- A queue file for `tcelm-a` with an estimated GPU-hour total. **Do not launch.**

### 4.5 Spark smoke tests (S5): engineering checks, not results

- 150 steps each, global batch 262,144 tokens (64 × 4,096), the production model, seed 0 init (x86 export), real data, 3 configs: baseline, multi-horizon self-target, multi-horizon EMA.
- **Check:** no NaN/Inf; the λ schedule applies as intended; the monitor runs within budget; the masks are active.
- **Measure:** the tokens/s overhead and peak memory of each variant vs baseline. These numbers set the iso-FLOP accounting.
- Results go in `reports/e2_prep.md`, marked **smoke test, not for comparison.**

### 4.6 Pre-registration documents (write now, before any E2 result)

1. **`docs/prereg/E2_screen.md`:**
   - **Variants:** runs 1–6.
   - **Primary metrics:** per-document bits per byte on `val_fwe_clean` and `val_web_raw` at 2.5B.
   - **Promotion rule:** improvement > 2 × SD (n = 5), or > max(2 × SD, range) (n = 3); beats both controls; no regression on the other validation sets beyond 2 × SD; LAMBADA and HellaSwag within 2 SE or better.
   - **Iso-FLOP rule:** an EMA winner also needs a 1.33×-token baseline comparison before promotion.
   - **Kill criterion:** no variant beats both controls → future-state prediction is dropped from the core architecture at this scale.
2. **`docs/prereg/EJ_conservative_dynamics.md`:** see section 6.
   - **Measures:** ρ, persistent-mode fraction, Markov consistency, in whitened coordinates.
   - **Objects:** the baseline's F3 operators (from X3), the E2 predictor's learned field (from the monitor), each at its candidate layers.
   - **Bands:** as in 3.3; null from shuffled pairs.
   - **Decision it informs:** whether E7/E8 can use one object as both field and energy, or need a separate field model.

---

## 5. Optional: Spark platform-equivalence run (owner approval needed)

**Purpose:** if the Spark can be shown to train equivalently to the H100, it can run cheap screening runs (e.g. E5 variants) while the H100 handles E2. Without this check, **no training run on the Spark may be compared against H100 baselines.** Platform differences (kernels, autotune, nondeterminism) are a confound otherwise.

- **Run:** seed 0, the d2.5B protocol (trunk to step 1,907, then the 477-step decay). Production config, init loaded from the x86 `s0_init` export (fingerprint-checked), same data. About 3 days at ~9.7k tokens/s.
- **Pass condition:** the Spark-trained `s0_2.5B_d` per-document bits per byte on all four validation sets falls within the H100 seeds' range at 2.5B. Benchmarks within 2 SE.
- **Fail:** the Spark stays an analysis and smoke-test machine.
- Start it only after S1–S5 are done, and pause it (checkpoint) whenever an E1 or E2-prep GPU job is needed.

---

## 6. Scope of E2 and later stages (brief, for long-term consistency)

| Stage | What it tests | Decided add-ons | Precondition |
|---|---|---|---|
| **E2 screen** | Multi-horizon future-state prediction vs baseline, at 2.5B | Dynamics monitor (4.2); the EJ measurement on the learned field; iso-FLOP control for EMA | G1 verdict, accepted E2 recommendation, owner go |
| **E2 confirm** | Winners × 2 seeds at 10B | Extend baseline seeds 1–2 to 10B from their 4.0B checkpoints (reserved) | A promoted variant |
| **EJ (new)** | Is sequence dynamics conservative (gradient-like)? | Baseline F3 operators + E2 learned field, whitened coordinates, pre-registered bands | X3 done; E2 screen done |
| **E3** | Velocity head vs velocity derived from predicted states | Expected null | E2 promoted |
| **E4** | Contextual displacement (probes on finished checkpoints) | Jacobian token-vs-context share: ‖∂h_t/∂e_t‖ vs ‖∂h_t/∂e_{<t}‖ | E1 R6 table (exists) |
| **E5** | Explicit frequency prior on the logits (global and per-domain, gated) | — | Unigram counts (exist); 2.5B screens on H100 (or on the Spark if section 5 passes) |
| **E6** | Relation-conditioned output field | — | Paired transformation data (after an SFT stage) |
| **E7** | Energy reranking of candidate blocks with hard negatives | — | A trained base model; independent of E2's outcome |
| **E8** | Iterative latent refinement | Cycle-map Jacobian (decode → re-encode) as manifold check and projection; field design informed by EJ | E7 passes |
| **E9–E12** | Multiple basins, hierarchy, faithfulness, scaling | — | Earlier gates |
| **Weight-space side track** | R1 head reading, M1 circuit seeding, M2 repair, P1 planted-fact unlearning, P2 backdoor audit | X4 retention = ground truth for R1; attribution patching as the control for agent-found circuits | Harness on top of E1 code |

---

## 7. Robustness rules for everything from here on (no shortcuts that cost us)

1. **One variable per comparison.** Recipe, data, data order and environment stay frozen. Any change means stop and report.
2. **Compare decayed models only,** at matched token counts, against the measured noise floor, using the pre-registered rule for that n.
3. **Controls are part of every experiment,** not optional extras: a parameter-matched MLP and MTP for E2; random-edit and gradient baselines for weight-space work; shuffled and untrained-model controls for every probe and dynamics measure.
4. **Pre-register before running:** metrics, thresholds, kill criteria. Alternative thresholds may be argued, but the original verdict is always reported.
5. **Matched compute is stated:** iso-parameter, iso-token and iso-FLOP, as applicable. EMA and any extra forward passes are counted.
6. **All training comparisons on the same platform** (H100) unless section 5 has passed. Evaluations of reported numbers on the H100.
7. **Coordinates are part of the claim:** any symmetry, rotation or "gradient-like" statement is made in whitened coordinates, with raw coordinates as a contrast.
8. **Negative results are reported as results,** with the same care as positive ones.
9. **Provenance on every number:** git commit, environment fingerprint, data manifest hash, model fingerprint, platform.
10. **Spend only within the approved caps.** New VMs, new caps and deleting data each need the owner's explicit approval.

---

## 8. Stop and report (in addition to the base and E1 TASKs)

1. Any J-test fails and can't be fixed without changing a definition in section 3.
2. X4's gate extraction can't reproduce the kernel's output (J3). Don't report half-lives from an unverified formula.
3. X5's BF16 vs FP32 check differs by more than 5% after reasonable fixes.
4. A Spark job would need more memory than the 75% cap allows, or would interrupt a running E1 job.
5. Any E2 component changes baseline behavior with its flags off (4.3).
6. The budget checkpoint (1.2) can't be posted on time, e.g. because of auth or monitoring problems.

---

## 9. Deliverables of this task

| # | Deliverable |
|---|---|
| X | X1–X5 implemented, tests J1–J6 passing, results in E1 report section 12, `dynamics` metrics, figures, and E2 recommendation items 9–10 |
| CS | E1 cross-seed parts updated as each P6 model lands; final version after the last model (or after the owner cuts s3/s4) |
| E2P | E2 components and monitor behind flags, tests passing, screen configs and queue file (not launched), `reports/e2_prep.md` with smoke-test overheads |
| PR | `docs/prereg/E2_screen.md` and `docs/prereg/EJ_conservative_dynamics.md`, committed before any E2 run |
| BC | The budget-checkpoint message (1.2) |
| DL | `DECISIONS.md` entries for every choice this document leaves open (e.g. the exact fla gate formulas, predictor width, monitor batch) |
