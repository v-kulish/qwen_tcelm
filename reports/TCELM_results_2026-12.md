# TCELM results, December 2026 (final for the intervention program at this scale)

**Status:** final, 2026-12-07.
- First drafted 2026-12-06 under decision D-071 D7 (`DECISIONS.md`), then finalized on the planner's answers of
  2026-12-07 (§6 there). The program at this scale is closed (§7); tag `tcelm-interventions-2026-12`.
- It is a synthesis of existing results only: no new analysis, training or GPU work went into it.
- **Addendum 2026-12-08** (planner's answers to the kernel checks): the nonlinear-readout result in §2.2, with K-1′
  added once it ran; one §5.1 row (K-1′ and the K-3 fingerprints, now done); one index row in §6. Nothing else
  changed.
- Every number is quoted from the file cited next to it. Where a handout and a primary report differ, the primary
  report is used.

**Audience:** a reader who knows nothing about the project. Section 0 gives the results. Sections 1–5 give the setup,
the evidence and the open items. Section 6 points to the detailed reports.

---

## 0. Summary

1. **Baseline and noise floor.** A 476.7M-parameter hybrid language model (21 Gated DeltaNet layers, 7 gated-attention
   layers, Qwen3.5 layout) was trained from scratch with five seeds to 2.5B tokens, three to 5B and one to 10B. The
   seed spread of per-document bits per byte (bpb) is small: SD 0.00055 on `val_fwe_clean` and 0.00065 on
   `val_web_raw` at 2.5B. Twice that, T = 0.00110 / 0.00130 bpb, is the threshold every intervention was judged
   against (`reports/E0_baseline.md` §3; `docs/prereg/E2_screen.md`, amendment 2026-12-04 04:45).
2. **Descriptive findings that replicate across seven models in two external families:**
   - the late-layer state has a slow document component, but it is a minority of the whitened variance (0.18 at
     layer 28 in our model, 0.20–0.24 at the last layer of all seven models);
   - beyond the next token, what is linearly predictable about future states is what a running mean of the past
     already holds (one-token lookahead);
   - the lag-1 linear dynamics of the state is mostly symmetric ("gradient-like") in whitened coordinates (with CIs
     in our model; point values only in the external models).

   Sources: `reports/A1_two_timescale.md` §0, §5.6; `reports/EJ_baseline_verdict.md` §2.
3. **Gated DeltaNet memory is limited by overwriting, not by decay.** This holds in our model and in two Qwen3.5
   models, and an intervention (H6) that fixed the decay exactly still lost writes to overwriting
   (`reports/A1_two_timescale.md` §5.5; `reports/h6_a2/h6_note.md`).
4. **No intervention improved the model at the 2.5B-token scale.** Seven training arms were screened, one seed each:
   - three future-state auxiliary losses (E2): one negative, two neutral, all above the highest baseline seed;
   - a context register (H4): neutral, used but redundant;
   - protected slow DeltaNet heads (H6): negative, and not a valid test of the idea because the protection failed;
   - a log-unigram output bias at initialization (S1): a real head start that lasted about 75 steps, then a small
     cost at 1B tokens; it does not qualify;
   - mimetic attention initialization (S2, as specified): neutral at 1B tokens (TE 1.003); it moves induction heads
     deeper but does not change loss; it does not qualify.

   Sources: `reports/E2_final.md` §2.1; `reports/h4_a1/h4_note.md`; `reports/h6_a2/h6_note.md`;
   `reports/headstart/notes.md`.
5. **Two analysis gates failed:**
   - contextual displacement is not better organized than the state itself (E4, G4);
   - an energy reranker does not beat log-probability on held-out factual swaps (E7, G6). The energy head is a
     machine-text detector, not a consistency checker.

   Sources: `reports/E4_displacement.md` §4; `reports/E7_phaseB.md`.
6. **Methods lessons:** per-target dose calibration with a named batch convention; a token-equivalent (TE) readout
   instead of raw bpb gaps; single-seed screening against a 5-seed band, with stated error rates; and manipulation
   checks and pre-checks at two scales, which kept one arm from running (H5) and sent S2's construction to the owner
   before launch (§4).
7. **X1 (SmolLM2 across training):** lookahead gain and influence distance grow with model size at equal tokens,
   not with training tokens, from 252B to 3T tokens (`reports/X1_note.md`).
8. **The intervention program at this scale is complete and closed** (E2, A-track, head-start screens; `DECISIONS.md`
   D-076). §7 lists the backlog directions with their re-entry conditions. The R1 blind head-reading study was not
   started and is parked (§5). Compute moved to the swe_llm models (`DECISIONS.md` D-077 onward).

---

## How to read this report

| Term | Meaning |
|---|---|
| bpb | Bits per UTF-8 byte of the validation text. Lower is better. "Per-document" means each document is evaluated from its first token (`DECISIONS.md` D-020). |
| `val_fwe_clean` | Held-out FineWeb-Edu minus the 1,384 documents with > 50% 13-gram overlap with training: 23,148 documents, 23.6M tokens (`reports/E0_baseline.md` §2). Primary metric 1. |
| `val_web_raw` | Documents from the FineWeb crawl CC-MAIN-2025-26, newer than the training crawls (`DECISIONS.md` D-005). Primary metric 2. |
| `*_small` | The smaller packed sets used for evaluations during training (trunk evals every 250 steps). |
| d2.5B | The 2.5B-token protocol: trunk to step 1,907, then a 477-step learning-rate decay to step 2,384. |
| T | 2 × the 5-seed SD at d2.5B: 0.00110 (`val_fwe_clean`) and 0.00130 (`val_web_raw`) bpb. "Δ (2.1 T)" means a difference of 2.1 × T. |
| TE | Token-equivalent: baseline tokens needed to reach the arm's loss ÷ the arm's tokens. TE > 1 = ahead (§4.2). |
| Seed band | Each baseline seed's TE against the mean of the other four (leave-one-out). |
| probe_id / probe_ood | 2,000 in-distribution validation documents (FineWeb-Edu and Cosmopedia) / 1,000 `val_web_raw` documents; 512 tokens each (`reports/A1_two_timescale.md` §1). |
| R4 | Whitened PCA-256 coordinates of a layer's state, the coordinates of most dynamics analyses. |
| μ_doc | The mean of a document's states over its 512 positions (non-causal; for analysis only). |
| Verdicts | candidate / neutral / negative under the single-seed policy (§1.4). |

**Reading single-layer differences.** With 5 seeds, a sixth model falls outside the seeds' [min, max] at a given layer
about one time in three by chance. A single-layer exceedance is therefore weak evidence; only patterns across layers
count (D-074; §4.3).

**Replication labels** used in section 2:
- **one model:** our seed 0 only (sometimes at several token counts);
- **5 seeds:** our five baseline seeds at 2.5B (sometimes also three at 5B);
- **7 models:** our model at 2.5B and 10B tokens, SmolLM2-135M / 360M / 1.7B (pure attention) and Qwen3.5-0.8B / 2B
  Base (hybrids), all through one code path (`reports/A1_two_timescale.md` §5.1).

---

## 1. Setup

### 1.1 Model

| Item | Value | Source |
|---|---|---|
| Layout | 28 layers: `[Gated DeltaNet × 3, gated attention] × 7`, so attention at layers 4, 8, …, 28 | `reports/E0_baseline.md` §1; `reports/A1_two_timescale.md` §5.1 |
| Parameters | 476,720,592 (embedding 50,331,648; attention layer 16,779,776; DeltaNet layer 14,710,928) | `DECISIONS.md` D-010 |
| Width | d = 1,024 | `reports/A1_two_timescale.md` §5.1 |
| Attention | 8 query heads, grouped-query attention 4:1, an elementwise sigmoid output gate computed by the query projection, QK-norm, partial RoPE on the first 64 of 256 head dimensions (θ = 1e7) | `DECISIONS.md` D-010, D-067 |
| Gated DeltaNet | 8 heads per layer; per-token decay g and write strength β (delta-rule update of a matrix state); depthwise causal conv (kernel 4) | `DECISIONS.md` D-010, D-050; `reports/hs12/hs12_precheck.md` |
| Output head | Tied to the embedding; vocabulary 49,152 (SmolLM2 tokenizer) | `DECISIONS.md` D-004, D-011 |
| Compatibility | The export loads in `transformers`' `Qwen3_5ForCausalLM` | `DECISIONS.md` D-010 |

The model is "Qwen3.5-like": it follows the `qwen3_5_text` reference layout exactly, with no design differences
(`DECISIONS.md` D-010).

### 1.2 Data and evaluation

- **Training data:** a 10.5B-token stream of FineWeb-Edu (dedup) and Cosmopedia-v2 from the smollm-corpus, in an
  85% / 15% mix, tokenized with the SmolLM2 tokenizer. Documents are packed into 4,096-token sequences with
  document masking (`DECISIONS.md` D-006–D-008, D-047).
- **Contamination checks:** hash dedup of validation against training, and 13-gram overlap scans (`DECISIONS.md`
  D-009, D-031).
- **Validation sets:** `val_fwe` / `val_fwe_clean`, `val_cosmo`, `val_web_raw`, and `val_long` (PG-19 books, for
  per-position loss) (`DECISIONS.md` D-005; `reports/E0_baseline.md` §2).
  - *Footnote (2026-12-08, D-085):* TCELM's bpb counts each token's bytes through `convert_tokens_to_string`, which
    turns 327 partial-UTF-8 tokens into U+FFFD (3 bytes). The byte totals are therefore 0.064% above the exact UTF-8
    bytes (`val_fwe_clean`), so every absolute TCELM bpb here is ≈ 0.0006 low. Deltas, seed SDs and TE are
    unaffected: all runs share the same byte count. `--exact-bytes` gives the exact count; the registered numbers keep
    the old rule.
- **Benchmarks:** 8 tasks through lm-eval: HellaSwag, ARC-E, ARC-C, PIQA, WinoGrande, OpenBookQA, LAMBADA, SciQ. They
  are used only as a no-regression check, because none resolves the seed spread (§4.3) (`reports/E0_baseline.md` §4).

### 1.3 Training protocol and runs

**Recipe** (frozen; `reports/E0_baseline.md` §1):
- global batch 256 × 4,096 tokens (≈ 1.05M tokens per step; `reports/handout_2026-12-06.md` §9);
- AdamW (0.9, 0.95), weight decay 0.1, gradient clip 1.0, z-loss 1e-4;
- WSD schedule: 500 warmup steps, peak LR 4e-3, then a 1−√ decay over the final 20%.
- Peak LR 4e-3 came from a 1B-token sweep. 8e-3 gave a loss lower by 0.004, about 2.2 seed SDs; 4e-3 was kept as the
  stability choice for the longer horizon (`DECISIONS.md` D-026; `reports/E0_baseline.md` §5).

**Runs.** Seeds differ in the init seed only; the data order is the same for every seed (`reports/E0_baseline.md` §1).

| Scale | Trunk | Decay | Seeds |
|---|---|---|---|
| 2.5B (d2.5B) | to step 1,907 | 477 steps, to 2,384 | 0–4 |
| 5B (d5B) | to step 3,815 | 954 steps, to 4,769 | 0–2 |
| 10B | the full run, 9,537 steps | final 20% | 0 |

- Branch resumes were bit-exact at every branch point (`reports/E0_baseline.md` §1).
- **G0 passed:** no unresolved instability; loss falls 2.5B → 5B → 10B on all four sets (seed 0 `val_fwe_clean`
  0.8775 → 0.8407 → 0.8129) (`reports/E0_baseline.md` §9).
- In every decay branch the largest gradient norm falls on the same step (2,045 for all five d2.5B branches). With a
  shared data order this marks hard batches. Every arm was later checked for the same peak ("pairing check")
  (`reports/E0_baseline.md` §7).
- **Hardware:** one preemptible H100 for training (≈ 103k tokens/s, MFU ≈ 0.343); a GB10 workstation ("Spark") for
  analysis (`reports/E0_baseline.md` §8).

### 1.4 Noise floor and the single-seed policy (D-057)

**Noise floor at d2.5B (n = 5; `docs/prereg/E2_screen.md`, amendment 2026-12-04 04:45):**

| Set | Baseline mean (bpb) | SD [95% CI] | T = 2 × SD | Seed range |
|---|---|---|---|---|
| `val_fwe_clean` | 0.87757 | 0.00055 [0.00033, 0.00158] | **0.00110** | 0.87672–0.87822 |
| `val_web_raw` | 0.91875 | 0.00065 [0.00039, 0.00187] | **0.00130** | 0.91765–0.91936 |

(Ranges: `reports/E2_final.md` §2.1.)

- The seed SD is 0.06–0.08% of the bpb value. The 2.5B → 5B gain (0.0366 bpb on `val_fwe_clean`) is about 67 SDs
  (`reports/E0_baseline.md` §3).

**Single-seed policy (D-057, owner, 2026-12-04; `DECISIONS.md` D-057; `docs/prereg/E2_screen.md`, owner deviation of
17:55):**
- Each arm runs **once**, with seed 0's init and data order, under the d2.5B protocol.
- It is compared with the **5-seed baseline mean** on per-document bpb on both primary sets. Δ = arm − mean.
- **Verdicts:**
  - candidate: Δ ≤ −T on at least one set and Δ < +T on the other;
  - negative: Δ ≥ +T on at least one set, and not a candidate;
  - neutral: anything else, read as "no effect at single-run resolution (±T)".
- Seeds 1–2 and controls run only for candidates. Promotion needs a 3-seed mean better than the baseline by > T, all
  three seeds below the baseline mean, and a win over the arm's controls by > T.
- **No arm became a candidate,** so no replication (H7) or 10B confirmation (H8) ever ran.

### 1.5 Compute used

| Item | GPU-h (H100) | Source |
|---|---|---|
| LR sweep (4 points) | 11.4 | `reports/E0_baseline.md` §8 |
| Seed 0: 10B run and 2.5B / 5B branches | ≈ 33.5 | `reports/E0_baseline.md` §8 |
| Seeds 1–4 (P6) | 51.0 | `reports/E0_baseline.md` §8 |
| E2 pilot | ≈ 2.2 | `docs/prereg/E2_screen.md`, amendment 2026-12-04 11:15 |
| H1, H2, H3 | ≈ 7.9, 7.9, 8.0 (incl. evals) | `reports/E2_final.md` §2.1 |
| H1–H4 and H6 together | ≈ 40 (of ≈ 39 committed) | `DECISIONS.md` D-066 |
| S1, S2 | ≈ 3.5, ≈ 3.1 (≈ 6.6 of ≈ 6.7 approved for the round) | `DECISIONS.md` D-073, D-074, D-076 |

**Summary by line** (H100 GPU-h; the analysis work ran on the Spark, a GB10 workstation, and is not counted):

| Line | GPU-h | What it bought |
|---|---|---|
| Baseline (LR sweep, seed 0 to 10B with branches, seeds 1–4) | ≈ 96 (11.4 + 33.5 + 51.0) | the recipe, the 5-seed noise floor, the 2.5B / 5B / 10B decayed models |
| E2: future-state auxiliary losses (pilot, H1–H3) | ≈ 26 (2.2 + 23.8) | three verdicts: negative, neutral, neutral (flagged) |
| A-track (H4, H6) | ≈ 16 (≈ 40 for H1–H4 + H6, minus H1–H3) | two verdicts: neutral (redundant); negative (not a valid test) |
| Head-start screens (S1, S2) | ≈ 6.6 | two screens, neither qualifies |
| **Total** | **≈ 145** | |

---

## 2. Descriptive findings (the baseline itself)

These are measurements of the trained baseline, not interventions. Each is labelled by how far it replicates.

| Finding | Replication | Main source |
|---|---|---|
| Slow document component rises with depth; 0.18–0.24 of whitened variance at the last layer | **7 models** (and 5 seeds) | `reports/A1_two_timescale.md` §6 |
| Residual: fast initial drop, tail to 9–11 tokens; less Markov than the state | **7 models** (and 5 seeds) | `reports/A1_two_timescale.md` §6 |
| Lookahead beyond a running mean only at k = 1 | **7 models** (and 5 seeds, 3 token counts) | `reports/A1_two_timescale.md` §6 |
| Overwriting, not decay, sets DeltaNet memory span | **one model** of ours (seed 0, 2.5B and 10B) **+ 2 Qwen3.5 models**; H6 adds an intervention (one seed) | `reports/E1_geometry.md` §8; `reports/A1_two_timescale.md` §5.5 |
| Gradient-like lag-1 dynamics in whitened coordinates | **5 seeds** at 2.5B, 3 at 5B, seed 0 at 10B, with CIs; **7 models** as point values without a band call | `reports/EJ_baseline_verdict.md` §2 |
| Influence distance grows with model size; ours is the most local | **7 models** (2 families) | `reports/A1_two_timescale.md` §5.3 |
| The opening does not anchor late states | **one model** of ours (seed 0); **5 external models** agree | `reports/A1_two_timescale.md` §6 |
| No attention sinks in our model | **one model** (seed 0) for our architecture; Qwen3.5 similar, SmolLM2 not | `reports/A1_two_timescale.md` §6 |
| The decay phase does not localize influence | **one model** (only seed 0 has stable-phase checkpoints) | `reports/A1_two_timescale.md` §4.1 |

### 2.1 Two timescales: a slow document component and a fast residual

**Result.** Late-layer states combine a slow, document-level component with a fast residual. The slow component grows
with depth, but in whitened coordinates it is a large minority of the variance, not the majority. Earlier planning
assumed "context-dominated" late states; that was corrected (`reports/A1_two_timescale.md`, addendum 2026-12-05 13:40).

**Evidence: context takes over from token identity with depth** (one model: seed 0 at 2.5B and 10B):
- Token identity explains 0.87 / 0.84 of the state variance at layer 4 (2.5B / 10B) and 0.23–0.30 at layers 22–28.
- Within-document cosine rises from 0.15 to 0.41 (2.5B) and 0.46 (10B); across documents it is ≤ 0.004.
- Source: `reports/E1_geometry.md` §3.
- A Jacobian measure agrees: the share of a state's sensitivity due to its own token falls from 0.93 at layer 2 to
  0.38–0.41 at layers 24–28 (`s0_10B_d`; 2.5B similar) (`reports/E4_displacement.md` §5).

**Evidence: the corrected share** (μ_doc variance share in R4; `reports/A1_two_timescale.md` §2.1, §5.2):

| Model | L4 | L12 | L20 | L24 | L28 / last layer |
|---|---|---|---|---|---|
| untrained | 0.006 | 0.006 | 0.006 | 0.006 | 0.006 |
| ours, 2.5B, 5 seeds (probe_id) | 0.026–0.029 | 0.050–0.060 | 0.089–0.116 | 0.151–0.164 | 0.176–0.178 |
| ours, 10B, seed 0 (probe_id) | 0.028 | 0.056 | 0.110 | 0.171 | 0.192 |
| 7 models, last layer (probe_ood) | — | — | — | — | 0.203–0.242 |

- **Within each family, the larger model has the larger share** at the last layer (SmolLM2 0.211 → 0.225 → 0.242;
  Qwen3.5 0.216 → 0.240) (`reports/A1_two_timescale.md` §5.2).
- The rise at layer 28 from 2.5B to 10B tokens (0.177 → 0.192) is **one model** (seed 0)
  (`reports/A1_two_timescale.md` §2.7).
- **Why the earlier picture differed:** in raw coordinates one mean direction carries 60–80% of the second moment
  (`reports/E1_geometry.md` §0), and the within-document cosine is 0.41–0.46. Whitening gives every direction equal
  weight. The μ_doc share in raw coordinates was not measured (`reports/A1_two_timescale.md` §8).

**Evidence: the residual e = z − μ_doc** (`reports/A1_two_timescale.md` §2.2–§2.4):
- **Fast drop, long tail.** Lag-1 autocorrelation is 0.38–0.42 at layers 20–28 (5 seeds); it falls below 1/e within 1.0–1.3
  tokens but is still 0.18–0.19 at lag 4 and falls below 0.1 only at 9–11 tokens. A single exponential with the same
  lag-1 value would be at 0.001 by lag 8. Same in all 7 models (below 0.1 at 8–11 tokens).
- **Less first-order Markov than the state:** ‖A₈ − A₁⁸‖/‖A₈‖ rises from 0.75–0.79 (state) to 0.86–0.90 (residual) at
  layers 24–28, in every trained model.
- **The near-persistent modes are the document mean.** At layers 24–28 the largest real eigenvalue of the lag-1
  operator falls from 0.92–0.94 to 0.82–0.86 when μ_doc is removed; no residual eigenvalue exceeds 0.9 in any trained model. The
  real/complex split itself stays.
- **Source identity lives in the slow part** (5 seeds only): a causal running mean decodes FineWeb-Edu vs Cosmopedia
  at ≥ 0.99 from position 8; the residual drops to 0.60–0.69 at position 128. The untrained model already decodes it
  from μ_doc at 0.92–0.95, so part of this is token statistics (`reports/A1_two_timescale.md` §2.6).

### 2.2 Lookahead is one token deep

**Result.** Future states are linearly decodable, but beyond one token, what is predictable is what a causal running
mean of past states already holds. This replicates across 5 seeds, three token counts and 7 models up to 2B
parameters. It is the main reason the future-state auxiliary losses of E2 had nothing to add (§3.1).

**Evidence:**
- **Future content is decodable:** the F3 cosine gain over copying the current state is 0.13–0.16 for every horizon
  k ∈ {1, …, 16} from layer 12 on, at 2.5B, 5B and 10B; the untrained model gives ≈ 0 (`reports/E1_geometry.md`
  §0, §7).
- **But it is mostly slow context (X2):** for k ≥ 4, a running mean of past states predicts the future state better
  than the current state does. Added to the running mean, the current state contributes +0.006 to +0.009 at k = 8
  and 0.0004–0.0015 at k = 16 (`reports/E1_geometry.md` §8).
- **On residual targets** (μ_doc-type slow part removed), the current state adds to a short running mean
  (`reports/A1_two_timescale.md` §2.5; layers 20–28, 5 seeds at 2.5B):

  | Horizon k | 1 | 4 | 8 | 16 |
  |---|---|---|---|---|
  | ΔR² of the state over the running mean | +0.021 to +0.027 | +0.001 to +0.002 | 0.000 to +0.0015 | \|gain\| ≤ 0.0002 |

- Training to 10B tokens does not change this (layer 24, k = 1: 0.0245 at 5B and 0.0247 at 10B, against 0.024–0.025
  for the 2.5B seeds) (`reports/A1_two_timescale.md` §2.5).
- **Across models:** at k ≥ 4 the gain is ≤ 0.002 in every model on probe_ood. At k = 1 it grows modestly with size:
  +14% across SmolLM2 135M → 1.7B, +15% across Qwen3.5 0.8B → 2B (`reports/A1_two_timescale.md` §5.6).
- **Caveat:** every lookahead measure here is linear, in 256 whitened dimensions. A nonlinear reader might find more
  (`reports/A1_two_timescale.md` §8).
- **Addendum 2026-12-08, nonlinear readouts (kernel checks K-1, after this report was finalized):** inconclusive (rule
  mis-specified by the planner). Substantively, kernel ≈ linear from k = 4 on.
  - Random-Fourier-feature (RBF kernel) readouts track the linear ones: the kernel increment is 1.11–1.14 × the linear
    increment at k = 4, and adds nothing at k ≥ 8, in all five 2.5B seeds and at 10B (layers 20–28).
  - The rule's "≤ 0.005" bound came from A1's residual targets with γ chosen on validation. The task fixed γ = 0.95 and
    raw targets, where the linear increment alone is 4–5 × the bound.
  - **K-1′, the matched re-run in A1's own setting** (residual targets, γ on validation; RFF and MLP readouts):
    inconclusive by its rule; no nonlinear lookahead.
    - At k = 4, neither nonlinear family adds anything over the linear increment: RFF ≤ 0.61 ×, MLP ≤ 1.09 ×
      Δ_lin = 0.0011–0.0018.
    - At k = 8 every increment is ≤ 0.0022.
    - The k = 8 ratio bound (≤ 1.5 × Δ_lin) failed at 5 cells, all ≤ 0.0008. Four of them come from near-tied γ
      choices that differed between the families; at matched γ one remains (`s0_10B_d` L28, 0.0006).
    - At matched γ, 13 of the 14 trained model-layers are within "shallow". The exception (`s0_10B_d` L28, k = 8) is
      0.0006 in absolute size.
    - The cross-γ comparison came from the planner's design: K-1′ chose γ per family, and the rule compared each family
      with Δ_lin at the linear γ. That is the comparison the checklist's matched-γ rule, adopted the same day, says
      not to make.
    - The kernel line is closed (≈ 6.8 Spark-hours in all); no more kernel compute unless a new question needs it
      (planner's answers 2026-12-08 noon §A1).
  - Sources: `reports/kernel_checks.md` (K-1, K-1′), `reports/kernel_checks_planner_report.md` §3,
    `reports/kernel_checks_k1p_note.md`, `docs/prereg/kernel_checks.md`.

### 2.3 DeltaNet memory is limited by overwriting, not decay

**Result.** Most Gated DeltaNet heads keep a write for only a few tokens. Where heads would retain longer by decay
alone, later writes with similar keys erase the earlier write first. This holds in our model and in Qwen3.5, and H6
reproduced it by intervention.

**Evidence: retention (X4, key-side half-life n½ of a write)**:
- **Ours** (seed 0, 2.5B and 10B agree closely): layers 1–3 have n½ ≈ 1 token; most other layers have medians of 3–20
  tokens. Layers 5, 15 and 17 keep writes for 37–59 tokens, while their decay alone would keep them 125–360 tokens.
  Layer 26: n½ 4–5 against decay-only 318–362. Censoring at 512 tokens ≤ 1% (`reports/E1_geometry.md` §8).
- **Qwen3.5** (`reports/A1_two_timescale.md` §5.5): Qwen3.5-0.8B layers 19 and 21 have n½ ≈ 1 token against
  decay-only 98–143; Qwen3.5-2B layer 13 has 14.5–16.5 against 198–268. Our layer 17: 55–59 against 340–384.
- **Intervention (H6, one seed):** with the decay of two heads per layer fixed at exactly 257 tokens and β ≤ 0.1,
  16 of 42 constrained heads still kept their writes for less than 64 tokens (§3.2) (`reports/h6_a2/h6_note.md`).

**Related findings:**
- **Early-layer memory use grows with training** (S-b; one model). Forcing zero decay in layers 1–3 costs +0.00099
  bpb at 2.5B and +0.00362 at 10B (×3.6); the same ablation of layers 5 / 15 / 17 costs +0.01335 / +0.01363 (2.5B / 10B)
  (`docs/prereg/A_track.md`, note 2026-12-04 19:40).
- **Decay parameters mostly keep their random init at 2.5B** (HS-12 pre-check; 5 seeds). In layers 5–27 the trained
  bias-only decay half-life stays within ×0.9–1.3 of each seed's own init, and the seeds do not converge (CV
  0.36–1.06). Only layers 1–3 move consistently: every seed shortens them 2.4–7×. The realized write strength β is
  consistent across seeds (CV 0.06–0.32) (`reports/hs12/hs12_precheck.md`).

### 2.4 Whitened dynamics are gradient-like (EJ)

**Result.** In whitened coordinates, the lag-1 linear operator of the state is mostly symmetric in every trained
checkpoint. The pre-registered verdict is **CONSERVATIVE**. The call depends on the coordinates and covers one-step
linear prediction only (`reports/EJ_baseline_verdict.md`, status block and §2.4).

**Evidence** (`reports/EJ_baseline_verdict.md` §2.2–§2.5):
- The measure is ρ(J) = ‖(J − Jᵀ)/2‖_F / ‖J‖_F with J = A₁ − I: 0 is symmetric; a random Gaussian matrix gives
  ≈ 0.705. Bands: gradient-like ≤ 0.35, mixed 0.35–0.6, rotational ≥ 0.6.
- **99 of 99 cells** (9 trained checkpoints × 11 layers) are gradient-like. ρ(J) is 0.088–0.294, and every 95% CI
  excludes the shuffled control (0.029–0.030).
- At layer 24 (the layer E2 used): 0.271 / 0.272 / 0.273 at 2.5B / 5B / 10B (seed 0); 0.270–0.275 across the
  5 seeds at 2.5B.
- The interpretation rule (overturn if ρ(A₁) ≥ 0.6) never triggers: ρ(A₁) ≤ 0.560.
- **7 models, point values only** (no CIs, no shuffled control): last-layer ρ(A₁) 0.237–0.263; no point at any depth
  reaches 0.6.
- E1 also found successive state changes anti-correlated (turning angles ≈ 113°), the signature of the J ≈ −I part
  of the dynamics (`reports/E1_geometry.md` §4).

**Caveats that stand** (`reports/EJ_baseline_verdict.md` §3.5, §4):
- **Coordinates:** in raw (unwhitened) PCA-256 coordinates, layer 28 reads "mixed" (ρ 0.41–0.43). There is no raw CI or
  shuffled control.
- **Identity term:** ρ(J) = D · ρ(A₁). At layers 4–18 the low ρ(J) comes partly (12–18) or mostly (4–8) from J ≈ −I.
  At layers 20–28 it does not (D 0.83–1.10, ρ(A₁) 0.227–0.347).
- **Lag 1 only:** A₈ differs from A₁⁸ by 0.72–0.79 of its norm, so the state is not a first-order linear system. The
  "single energy" reading applies to this operator, not to the sequence dynamics as a whole.
- The untrained model reads "mixed" by the literal rule (A₁ ≈ 0).
- EJ's second half (the dynamics learned by an E2 head) was dropped with E2 (`DECISIONS.md` D-062).

### 2.5 Locality, sinks and the opening

**Result.** Our model's influence is very local, and it has no attention sinks (seed 0). In all seven models,
replacing the document opening moves late states no more than replacing a span in the middle.

**Evidence: influence by distance (X5).**
- The mean influence distance at the last layer is 3.1–3.3 tokens in our model on probe_ood. It grows with model
  size within each family: SmolLM2 5.2 → 10.8 → 14.4 tokens, Qwen3.5 4.9 → 6.6 (`reports/A1_two_timescale.md`
  §5.3).
- **Correction: the decay phase does not localize influence** (one model). At layer 28, stable checkpoints give
  4.3–5.0 tokens and decayed ones 4.5–4.8 (probe_id). The earlier claim came from a threshold-based statistic that
  jumps between 3.4 and 24 tokens (`reports/A1_two_timescale.md` §4.1; `reports/E1_geometry.md`, addendum N9).
- **Noise:** two X5 runs of one model differ by up to 11% (probe_id) and 24% (probe_ood)
  (`reports/A1_two_timescale.md` §7). Across our 5 seeds the layer-28 mean distance spans 3.88–5.04
  (`reports/h4_a1/h4_note.md`, addendum 2026-12-06 06:00); the seed spread is wide, about ×2
  (`reports/handout_2026-12-06.md` §3).
- **Far uptick = mostly a first-token effect.** Influence from 128–256 tokens back rises again mainly when the source
  is the document's first token (for target 256 at k = 256: 4–13× the 16–64-token minimum; single model `s0_10B_d`).
  Part of the effect depends on the target being near the start, which a pure first-token account does not cover.
  All 7 models show the first-token uptick on probe_id; ours shows none on probe_ood (one model)
  (`reports/A1_two_timescale.md` §4.2, §5.3).

**Evidence: sinks** (`reports/A1_two_timescale.md` §5.4; one model of ours):

| Model | Heads with > 2× uniform attention on positions 0–31 |
|---|---|
| ours (2.5B, 10B) | 0 of 56 |
| Qwen3.5-0.8B / 2B | 4 of 48 |
| SmolLM2-135M / 360M / 1.7B | 85% / 88% / 91% |

Both gated-attention models (ours, Qwen3.5) lack strong sinks.

**Evidence: the opening** (N8; seed 0 for ours, 5 external models agree):
- Replacing tokens 0–15 changes the states at positions 300–511 about as much as replacing tokens 200–215: the
  opening/middle ratio is 0.79–1.30 for layer-28 cosine distance and 0.94–1.12 for |ΔNLL|. Mean ΔNLL is +0.012 to
  +0.013 nats/token at the opening and +0.010 to +0.013 in the middle (`reports/A1_two_timescale.md` §0, §3).
- In no model does the opening dominate (ratios 0.54–1.30 cosine, 0.91–1.13 |ΔNLL|), even in SmolLM2, whose heads put
  nearly all their attention there. Attention mass is not dependence (`reports/A1_two_timescale.md` §5.4).
- **Design limit:** equal effects at 285 and 85 tokens of distance mean either no fading over that range, or a
  special start that offsets its distance. N8 cannot separate the two (`reports/A1_two_timescale.md` §3).

**Evidence: attention layers do not "just average"** (C-2; seed 0 at 2.5B and 10B):
- No attention layer reaches the pre-registered averaging share of 0.75 at both scales on both sets.
- At layers 12 and 16, replacing attention by an average costs *more* than removing the layer (share −0.44 to −0.71
  at layer 12).
- Where an average substitutes at all, the best is uniform or a 16-token EMA, never a 256-token EMA.
- Source: `reports/a_track/capacity_note.md`.

---

## 3. Interventions and verdicts

### 3.0 Verdict table

Single seed per arm (seed 0 init and data order), d2.5B unless stated, against the 5-seed mean (§1.4). Negative Δ is
better. TE "*" = extrapolated below the 2.5B baseline. Sources per row are in the subsections; TE values are from
`reports/te_summary.md`.

| Arm | What it changed | Δ `val_fwe_clean` (× T) | Δ `val_web_raw` (× T) | Verdict | TE trunk @1,907 / decayed (fwe, web) | Key caveat |
|---|---|---|---|---|---|---|
| **H1** (E2 run 3) | future-state auxiliary loss, multi-horizon, λ_ref = 0.0952 | +0.00305 (2.8) | +0.00326 (2.5) | **negative** | 0.956 / 0.944*, 0.941* | one seed; controls never ran |
| **H2** (E2 run 4) | same target, λ_ref / 4 | +0.00089 (0.8) | +0.00094 (0.7) | neutral | 0.990 / 0.984*, 0.982* | one seed; above the highest baseline seed on both sets |
| **H3** (E2 R2-A) | residual (lookahead) target with a dose controller | +0.00070 (0.6) | +0.00081 (0.6) | neutral, flagged | 0.998 / 0.987*, 0.985* | ran at ≈ 26% of its intended dose in the trunk; benchmark-mean flag |
| **H4** (A-1) | context register: 6 EMAs of a layer-14 projection, gated write into layer 15 (+0.79M parameters) | −0.00020 (−0.19) | −0.00024 (−0.19) | neutral | 0.999 / 1.004, 1.005 | within seed noise (paired: better than 4 of 5 seeds); LAMBADA flag |
| **H5** (A-3) | conv mixer in layers 1–3 | — | — | **not run** | — | pre-check S-b failed at 10B |
| **H6** (A-2) | 2 heads per DeltaNet layer: decay fixed at 256 tokens, β ≤ 0.1 | +0.00230 (2.1) | +0.00230 (1.8) | **negative** | 0.965 / 0.958*, 0.958* | **not a test of A-2**: protection failed in 16 of 42 heads |
| **S1** (HS-2) | trainable output bias initialized to log unigram frequency; trunk to step 1,000 only | trunk only: +0.0030 vs seed 0 (`val_fwe_small`) | +0.0018 vs seed 0 (`val_web_raw_small`) | **does not qualify** (TE 0.979 ≤ 1.019) | 0.979 at step 1,000 / — | one seed; no decay; T does not apply to trunk sets |
| **S2** (HS-13) | mimetic attention init (as specified; the 2% step-0 rule waived for the VO half, D-074); trunk to step 1,000 only | trunk only: +0.0001 vs seed 0 (`val_fwe_small`) | −0.0010 vs seed 0 (`val_web_raw_small`) | **does not qualify** (TE 1.003 ≤ 1.019; neutral) | 1.003 at step 1,000 / — | one seed; no decay; induction heads relocated (layers 16/20/24 vs 12/16), no loss effect |

Gated analysis experiments (not training arms):

| Experiment | Gate | Result | Source |
|---|---|---|---|
| E4: contextual displacement | G4 | **FAIL** | `reports/E4_displacement.md` §4 |
| E7 phase B: energy reranking | G6 | **FAIL** | `reports/E7_phaseB.md` |
| EJ: baseline dynamics | pre-registered call | **CONSERVATIVE** (whitened coordinates; §2.4) | `reports/EJ_baseline_verdict.md` |

### 3.1 E2: future-state auxiliary losses (H1, H2, H3)

**Result.** At 2.5B tokens, future-state auxiliary losses cost bpb roughly in proportion to their realized dose. No
arm, dose or position bin shows a gain. E2 is closed (`reports/E2_final.md` §6; `DECISIONS.md` D-062).

**Design** (`reports/E2_final.md` §1):
- **Round 1 target:** the layer-24 state, RMS-normed, centered by a running mean and projected to 256 dimensions by a
  fixed random orthonormal matrix. A 2-layer MLP on the final hidden state predicts it at horizons k ∈ {1, 2, 4, 8, 16}
  (weights 1, 1, 1, 1, 0.5), with a cosine loss.
- **Dose:** λ_ref = 0.07 / 0.736 = 0.0952, so that the auxiliary gradient is 7% of the next-token gradient (median per
  4-sequence micro-batch, all backbone parameters, at the 2.0B-token checkpoint).
- **Round 2 target (R2-A):** the mean of the next 16 projected states minus a causal running mean (γ 0.95), i.e. the
  part a running mean cannot predict. A controller was meant to hold the realized dose at D* = 0.110 (global batch,
  backbone, λ included); in the trunk it could not, because λ hit its cap (see "Not tested" below).
- The pre-registered screen had 7 runs plus controls. Under D-057 only runs 3 (H1) and 4 (H2) and R2-A (H3) ran.

**Evidence: cost follows dose** (`reports/E2_final.md` §2.2):

| Arm | Trunk dose (global batch, backbone, λ incl.) | Decay dose | Δ `fwe_clean` | Δ `web_raw` |
|---|---|---|---|---|
| H1 | 0.109 | 0.175 | +0.00305 | +0.00326 |
| H2 | 0.024 | 0.038, 0.063 | +0.00089 | +0.00094 |
| H3 | 0.029 | 0.077–0.121 (mean 0.103) | +0.00070 | +0.00081 |

- Same target: a quarter of the λ gave a 4.6× lower realized dose and a 3.4–3.5× smaller cost. Two points;
  descriptive.
- Every arm is above the highest baseline seed on both sets. H3 exceeds the highest seed on `val_fwe_clean` by only
  0.00005 (`reports/E2_final.md` §2.1).
- **Per position:** no bin gains in any arm. H1's cost grows slightly with position; H2 is flat at ≈ +0.0009 after 32
  tokens (`reports/E2_final.md` §2.3).
- **Gradient conflict:** cos(∇aux, ∇CE) on the global batch was −0.24 for H1 at step 1,907, against −0.04 … −0.07 at
  the calibration point. It was near zero for H2 after step 500. Per token at the head's input it was +0.036
  (median), so the conflict appears only after summing over tokens and through the backbone
  (`reports/E2_final.md` §3).
- **Benchmarks:** H3's 8-task mean is 1.65 seed SDs below the baseline, with 7 of 8 tasks below the mean; it is
  flagged under the later mean rule. Its verdict stays neutral (`reports/E2_final.md` §2.5; `DECISIONS.md` D-062 Q9).

**Mechanism** (`reports/E2_final.md` §3): §2.2's one-token lookahead. Beyond k = 1 the predictable part of future
states is what a running mean holds, which the next-token objective already extracts. Round 1's long horizons mostly
target the slow document component the model already carries; R2-A targets exactly the residual that has nothing
predictable in it.

**Not tested** (`reports/E2_final.md` §4):
- R2-A at its intended trunk dose. The controller was capped at round 1's λ_ref (0.0952). R2-A's own λ_ref, not
  calibrated before launch, is 0.463 (4.9× larger). The trunk dose averaged 0.029 (26% of D*); only the decay ran at
  D*. Round 2 was closed on three grounds: no lookahead to add, cost follows dose, and no gain at D* in the decay
  (`docs/prereg/E2_round2.md`, note 2026-12-05 13:15).
- The MTP-matched and shuffled-target controls, the high dose, the EMA teacher, k = 1-only targets, R2-B, the
  iso-FLOP control and the E2-PC projection variant (H9, not approved).

### 3.2 A-track: architectural changes (H4, H5, H6) and capacity checks

The A-track tested three changes motivated by E1 and A1: an explicit slow-context lane (A-1), a cheaper mixer for the
near-memoryless early layers (A-3) and protected slow DeltaNet heads (A-2) (`docs/prereg/A_track.md` §1). Each arm
also carried a "late-bloomer" rule: a neutral arm whose trunk improves fast enough, or that gains at late positions,
would be extended to d5B. It never triggered (`docs/prereg/A_track.md`, amendment 2026-12-05 12:59).

#### H4 (A-1 context register): neutral; used but redundant. Closed at this scale.

**Design** (`docs/prereg/A_track.md` §3): the layer-14 output is projected to 6 groups of 64 dimensions, each kept as
a causal EMA with a fixed half-life (16, 32, 64, 128, 256, 512 tokens), reset at document starts. A zero-initialized
projection, times a per-token sigmoid gate, adds it back into the residual stream at layer 15's input. Added
parameters: 787,457 (`reports/handout_2026-12-05.md` §5).

**Result** (`reports/h4_a1/h4_note.md`):
- Δ = −0.00020 / −0.00024 (−0.19 T on both sets). It is the first arm below the baseline mean, well inside T.
- **Paired documents:** better than seeds 0, 2, 3 and 4, worse than seed 1, so the difference is within seed noise.
- **TE:** the first decayed TE above 1 (1.004 / 1.005), not extrapolated; trunk "inside the band, rising" (0.955 at
  step 500 → 0.999 at 1,907).
- **Per position:** the gain per token is largest at the document start ([0, 32): −0.00059 on `fwe_clean`) and fades
  with position. No bin exceeds 2 seed SDs. The pre-registered signature (gain mainly at positions ≥ 128) holds only
  by byte share on `fwe_clean` (77%), not on `web_raw` (49%).
- **Late-bloomer:** (a) the trunk improvement is −0.00002 against a threshold of 0.00121; (b) no late bin qualifies.
- **Benchmarks:** LAMBADA z −3.45 (t −3.15 on 4 df, one-sided p ≈ 0.017). Across ≈ 32 task × arm comparisons, a value
  this extreme appears by chance about 43% of the time. It is flagged, not acted on (`DECISIONS.md` D-066).

**The register is used but redundant** (reading of record, `DECISIONS.md` D-066; `reports/h4_a1/h4_note.md`):
- The gate opens with position (0.12 → 0.31); every half-life group is learned, the short ones most; the write is
  ≈ 3% of the state norm.
- The X2-type lookahead gap at layers 20–28 is inside the 5 seeds' range at every k; the second half of the
  pre-registered signature is not met.
- Layer 24's μ_doc share (0.172) is above all 5 seeds (0.151–0.164), but layer 28 is back to baseline.
- Attention mass at distance ≥ 128 shows no systematic change.
- **X5 against all 5 seeds:** H4 is more local at layers 8–14 and 26–28 and inside the seed range at layers 15–25, where
  the register operates. An earlier "≈ 0.5× seed 0's far influence" was mostly seed 0 sitting at the less local end
  (`reports/h4_a1/h4_note.md`, addendum 2026-12-06 06:00).

**Capacity checks** (rules committed before running; `reports/a_track/capacity_note.md`):
- **C-1 (did the register free attention capacity?): MIXED.** Mean-ablating attention layer 16 costs more in H4 than
  in any seed (0.0256 vs 0.0158–0.0233 on `fwe_clean`); layer 20 costs less (0.0117 vs 0.0128–0.0267); layers 24 and
  28 are within range. "Freed" needed ≥ 2 layers below every seed. The pattern reads as a shift of work from layer 20
  to 16, not freed capacity. H6 shows the same layer-16 excess, and with 5 seeds a new model falls outside [min, max]
  with probability ≈ 1/3 per layer by chance (`reports/h6_a2/h6_note.md`, C-1 section).
- **C-2 (which attention layers mostly average?): none** (§2.5). So the planned swap "register in, averaging
  attention layer out" has no target layer at this scale.

**Closed at this scale** (`DECISIONS.md` D-071 D3). Backlog: long context and capacity-starved regimes.

#### H5 (A-3 conv mixer in layers 1–3): not run

The pre-registered pre-check S-b required that zeroing the DeltaNet decay in layers 1–3 cost < 0.005 bpb and < 1/5 of
a control ablation, at both 2.5B and 10B. It passed at 2.5B (ratio 0.07) and failed at 10B (0.27). H5 was dropped as
the rule says, saving ≈ 7.8 GPU-h (`docs/prereg/A_track.md`, note 2026-12-04 19:40; `DECISIONS.md` D-059).

#### H6 (A-2 protected slow heads): negative, and not a valid test. Closed at this scale.

**Design** (`docs/prereg/A_track.md` §5): in all 21 DeltaNet layers, heads 6 and 7 get a constant decay with a
256-token half-life and a write strength β = 0.1 · σ(b) ≤ 0.1. No parameters are added.

**Result** (`reports/h6_a2/h6_note.md`):
- Δ = +0.00230 on both sets (2.1 T / 1.8 T): negative. On paired documents H6 is worse than every seed.
- **The cost is flat across positions:** +0.0022 to +0.0025 bpb in every bin, each beyond 2 seed SDs. Longer retention
  bought nothing at late positions.
- TE: trunk "ends below the band, falling" (0.983 at step 500 → 0.965 at 1,907); decayed 0.958 (≈ −4% tokens).
- **Benchmarks:** a per-task flag on PIQA (z −2.50, t −2.28); no mean flag.

**Protection check: FAILED** (rule fixed before any H6 data, `DECISIONS.md` D-065):
- The rule needed every constrained head to keep its key-side median half-life ≥ 64 tokens. 16 of 42 heads failed,
  in layers 1–3, 5, 21–23 and 25–27. The middle layers 6–19 passed. The strict per-t0 reading and probe_ood agree.
- The decay constraint itself held exactly (decay-only half-life 257 tokens in every constrained head). Overwriting cut
  retention short.
- The protection still lengthened retention about 8× overall (median of head medians 74.5 tokens, against 9 for the
  same heads in seed 0).
- **So H6's negative verdict is not a test of the A-2 idea.** It shows that a β cap of 0.1 plus a fixed 256-token decay
  does not protect writes in the early and late layers.

**What else H6 shows:**
- **X5:** more influence from far back at layers 3–21, against all 5 seeds (`reports/h4_a1/h4_note.md`, addendum
  2026-12-06 06:00); layers 25–28, where protection failed, are inside the seed range. Over layers 15–28 the far
  influence is 1.40× (attention layers) and 1.39× (DeltaNet layers) the seed mean, which stays inside the seed spread.
- **C-1 add-on:** H6 relies more on attention layers 16 and 24 than any seed, and its total attention reliance is at
  or above the seeds' maximum. That fits a DeltaNet backbone weakened by two constrained heads per layer.

**Closed at this scale, with no redesign** (`DECISIONS.md` D-071 D4). Two findings stand: overwriting, not decay,
limits DeltaNet memory; and partial protection cost bpb uniformly. Backlog: long context (32k).

### 3.3 Head-start screens (S1, S2: neither qualifies)

**Question** (`docs/prereg/headstart_screens.md` §1): does an initialization that hands the model something it would
otherwise learn put it ahead at ≈ 1B tokens, by more than seed noise?

**Protocol** (`docs/prereg/headstart_screens.md` §3–§4): seed 0, trunk to step 1,000, no decay. A screen qualifies if
its TE on `val_fwe_small` at step 1,000 is > 1.019, the upper edge of the seeds' leave-one-out band. Only step 1,000
decides. The first qualifying screen would continue to d2.5B (pre-approved).

#### S1 (HS-2): output bias initialized to log unigram frequency. Does not qualify.

**Motivation:** the S-e pre-check found the baseline already carries a log-unigram prior in its mean final state
(Pearson 0.84, slope 1.11, 5 seeds) and spends ≈ 0.77 of its final-state norm on that mean direction. An explicit
bias might take that job over (`reports/E5_precheck_Se.md`, summary; `DECISIONS.md` D-069).

**Result** (`reports/headstart/notes.md`, entry 06:55; `DECISIONS.md` D-073):

| Step | `val_fwe_small` bpb: S1 / seed mean / seed 0 | TE [seeds' band] |
|---|---|---|
| 250 | 1.2679 / 1.2585 / 1.2760 | — |
| 500 | 1.0970 / 1.0950 / 1.0972 | 0.991 [0.962, 1.026] |
| 750 | 1.0218 / 1.0199 / 1.0204 | 0.990 [0.992, 1.027] |
| 1,000 | 0.9857 / 0.9831 / 0.9827 | **0.979** [0.990, 1.019] |

- **The head start is real but brief:** −3.2 nats of training loss at step 1 (7.85 against 11.0), −0.14 at step 75.
- A bump during warmup peaks at step ≈ 105 (+0.37 above the seed mean). From step 750 on, S1 is slightly behind every
  seed.
- **The mechanism worked as designed:** the bias kept the prior (correlation with its init 0.9997), and the final state
  stopped encoding it (state slope 0.022 against seed 0's 1.022). The mean-direction share fell from 0.661 to 0.571.
- **But the freed capacity did not pay at 1B tokens.** Whether the small cost persists is not tested: there is no
  continuation.
- **Attention fingerprint (single seed, descriptive):** S1's induction heads sit one attention layer deeper than seed
  0's (layers 16 and 24 vs 12 and 16). Seed 0 is the only baseline with a 1B export, so seed variation in circuit
  placement is unknown (`reports/headstart/notes.md`, addendum 07:35; `reports/headstart/fingerprints.md`).

#### S2 (HS-13): mimetic attention initialization. Does not qualify.

The pre-registration requires loss and global gradient norm within 2% of the baseline at step 0
(`docs/prereg/headstart_screens.md` §2). The construction as specified fails that check on the GPU
(`reports/headstart/notes.md`, entry 04:55):

| Option | Δ loss at step 0 | Δ global grad norm | 2% check |
|---|---|---|---|
| A: as specified (QK ∝ I, VO ∝ −I at the baseline's output size) | +0.04% | +7.2% | **fail** |
| B: QK half only | −0.01% | −1.6% | pass |
| C: weak −I | −0.01% | −1.3% | pass |
| D: full structure at 41% of the baseline's attention output size (o 0.27) | +0.02% | +1.4% | pass |

- Why A fails: an output aligned with −I shrinks the small step-0 residual stream, and later RMSNorms scale the
  gradients up (DeltaNet +17%). The loss does not move.
- The agent recommended D at o 0.27. **The owner chose A**, the construction as specified, with the 2% rule waived for the
  VO half and an abort rule (`DECISIONS.md` D-074). D would have confounded scale with structure.
- **Result** (`reports/headstart/notes.md`, entry 16:55; `DECISIONS.md` D-076): **does not qualify.**
  - TE on `val_fwe_small` is 1.004 / 1.001 / **1.003** at steps 500 / 750 / 1,000: inside the band and flat.
  - Paired with seed 0 at step 1,000: +0.0001 / −0.0010 bpb.
  - No abort: the largest 10-step excess over the seeds' maximum was +0.047 nats.
- **The step-0 gradient excess left no trace.** The full-batch gradient norm was *below* seed 0's for ≈ 100 steps, and
  the update ratios by group stayed close to the seeds' range (small exceedances both ways). The 8-sequence check did
  not predict the full-batch sign.
- **Fingerprint:** induction heads at layers 16, 20 and 24 (head max 0.93, 0.54, 0.46), against seed 0's 12 and 16.
  Both screens lost seed 0's layer-12 head, so its placement is fragile. Descriptive only.

#### Other head-start items

- **HS-12 (DeltaNet decay init): parked**, both forms. At 2.5B the decay timescales are mostly set by initialization;
  only layers 1–3 move consistently, and S-b found those layers cost < 0.005 bpb when made memoryless
  (`DECISIONS.md` D-071; `reports/hs12/hs12_precheck.md`).
- **HS-14 (running-mean heads at init): dropped.** The E5 full frequency-prior screen is not in this round
  (`DECISIONS.md` D-071).

### 3.4 E4: contextual displacement. G4 fails.

**Question:** is the displacement δ = s − b(x), the state minus the token's context-free state, better organized for
linear probes than the state s itself (`reports/E4_displacement.md` §1)?

**Result** (`s0_10B_d`, 1,000 training examples; `reports/E4_displacement.md` §3–§4):

| Family | D − S at S's best layer [95% CI] |
|---|---|
| Word sense (WiC) | −0.010 [−0.032, +0.012] |
| Syntax (UPOS) | **−0.133** [−0.139, −0.127] |
| Coreference (GAP) | −0.013 [−0.022, −0.006] |
| Discourse | +0.000 [−0.003, +0.004] |
| Out-of-context detection | −0.002 [−0.005, +0.001] |

- δ drops token identity: neutral for context-level tasks, harmful for token-level ones.
- Regressing frequency out of δ lowers scores in 48 of 50 cells, so frequency carries information here.
- The same pattern holds for `s0_2.5B_d` and `s1_2.5B_d`.
- G4 needed ≥ 2 families passing three criteria at one layer; no layer does.

### 3.5 E7 phase B: energy reranking. G6 fails.

**Question:** can an energy head, trained to tell the true 16-token continuation from negatives, rank candidates
better than the proposal model's own log-probability? Do trajectory features help (`docs/prereg/E7.md` §1)?

**Result** (`reports/E7_phaseB.md`):
- **The energy head works on what it was trained to see.** V1 (plain head) and V2 (plus trajectory and context
  features) rank the gold block first in 0.230 and 0.215 of test contexts, against 0.084 for log p (V0).
- **It fails on held-out factual swaps (T6).** Gold against the same block with one name or number swapped is ranked
  correctly by V0 in 0.944 of contexts, by V1 / V2 in 0.778 / 0.783. The head learned topic, style and fluency, not
  consistency.
- **Held-out generator:** V1 0.706 > V2 0.681 > V0 0.584. The trajectory features make it slightly worse.
- **Reranking proxy:** no score picks a better continuation than a random proposal sample (next-32-token NLL).
- G6 needed V2 to beat both V0 and V1 on T6 and on the held-out generator. It fails on both.
- **For later work (E8):** do not carry these trajectory features forward; a consistency scorer needs T6-style
  negatives in training.
- **Closing wording (D-074):** E7 is closed, and E8 stays parked because its trigger (G6 passes) was not met.
  - The energy head is a good detector of model-generated text, and it transfers to another model's samples:
    against the proposal's own samples 0.65 vs log p's 0.43; against the held-out generator 0.71 vs 0.58.
  - It is not a consistency checker (entity and number swaps: 0.78 vs 0.94), and it gives no reranking gain.
  - This is a modest descriptive positive.

---

## 4. Methods contributions

### 4.1 Per-target dose calibration, and the batch-convention trap

**Result.** "Dose" (the ratio of auxiliary to next-token gradient norm) is only meaningful with three labels: the
parameter group, the batch convention and whether λ is included. Twice in E2, a number that compared different
conventions fed a decision or a proposal. Both were caught and withdrawn (`reports/E2_final.md` §5).

**Case 1: run 3's "drift"** (`DECISIONS.md` D-053, D-056 Amendment 2; `reports/handout_2026-12-04_eve.md` §1):
- During H1 (run 3), the logged dose looked 3.3× above target, and the screen order was changed on that basis.
- That number compared the layers group with a backbone-group target, and global-batch gradients with a
  per-micro-batch calibration. On the backbone group with global-batch gradients it was 2.0× (Amendment 1).
- Measured in the calibration's own convention (median per 4-sequence micro-batch, backbone, λ included), run 3 was at
  0.054, 0.78× the target. The order deviation was withdrawn.
- **The mechanism:** over a 256-sequence global batch, the next-token gradient's noise averages out while the auxiliary
  gradient stays coherent. The global ÷ per-micro-batch ratio was 1.57 at the calibration point and 2.79 in run 3 at
  step 1,907. So the global-batch dose rises even when the per-micro-batch dose does not.
- The ratio also grows with batch size (0.75 at 64 sequences, 1.57 at 256), so ratios compare only at equal batch
  size (`reports/E2_final.md` §5).

**Case 2: R2-A's D*** (`docs/prereg/E2_round2.md`, note 2026-12-05 05:40 and correction 13:10):
- A note compared R2-A's global ÷ median ratio (0.66, over 64 sequences) with round 1's k_cal (1.57, over 256) and
  derived a target D* ≈ 0.046. Like for like at 64 sequences, round 1's ratio is 0.75, close to R2-A's 0.66. The
  ≈ 0.046 was withdrawn.
- Separately, H3 ran with round 1's λ_ref as its controller cap, because R2-A's own λ_ref (0.463) was not calibrated
  before launch. That capped H3 at ≈ 26% of its intended trunk dose (§3.1).

**Standing rule** for any dose-controlled auxiliary target (`DECISIONS.md` D-062 Q6):
1. calibrate the target's own λ_ref (frozen-baseline method, median per 4-sequence micro-batch, all backbone
   parameters, dose 0.07);
2. measure its own k_cal (256-sequence global ÷ median) at the calibration checkpoint;
3. set D* = 0.07 × that k_cal;
4. cap λ at 4 × its own λ_ref;
5. run a 300-step controller check before the main run.

**Controller design** (`reports/handout_2026-12-04_eve.md` §3; `docs/prereg/E2_round2.md`, amendment 2026-12-04
18:00): smoothing the realized dose mixes doses measured at different λ and overshoots (0.30 overshoot, 11 steps to
settle). Smoothing the dose *per unit λ* passes the step, ramp and noise tests and was adopted.

### 4.2 The TE readout, and why raw bpb gaps mislead

**Definition** (`docs/prereg/A_track.md`, amendment 2026-12-04 20:15): at each evaluation point, TE = baseline tokens
needed to reach the arm's loss ÷ tokens the arm has trained on.
- Trunk points use the trunk evals every 250 steps against the mean baseline curve, interpolated in log tokens.
- The decayed point uses per-document bpb against the 2.5B / 5B / 10B decayed baselines. If the arm is worse than the
  2.5B baseline, the value is extrapolated and marked.
- The noise band is each seed against the mean of the other four.
- Shape descriptors ("cost", "head start", "late bloomer", "durable", "no clear effect") were frozen before H4's TE
  was computed (`docs/prereg/A_track.md`, amendment 2026-12-05 12:59). TE is descriptive and changes no verdict.

**Why it matters: run 3** (`reports/E2_final.md` §5; `docs/prereg/E2_screen.md`, note 2026-12-05 13:15):
- H1's trunk bpb gap against seed 0 halved between steps 500 and 1,500 (+0.0071 → +0.0031). It looked like catching up.
- Its TE stayed flat at ≈ 0.96 over the same span, because the baseline's slope per unit log tokens fell at the same
  rate (0.24 → 0.10 bpb).
- **A shrinking bpb gap across training stages is not catching up.** Gaps between arms are read in token terms.

**Other lessons from TE:**
- H4's decayed TE of 1.004 is the first above 1, yet H4 is neutral and within seed noise on paired documents. TE above
  1 is not by itself a gain (`reports/h4_a1/h4_note.md`).
- Early trunk points are noisy: H1 and H2 had warmup loss spikes, and H2's step-250 point was unusable
  (`reports/handout_2026-12-05.md` §3). That is why the head-start rule reads only step 1,000
  (`docs/prereg/headstart_screens.md` §4). S1 shows why a late read is needed: its head start lasted about 75 steps
  (`reports/headstart/notes.md`).

### 4.3 Single-seed screening and its error rates

**Result.** The policy was adopted to free GPU hours for new arms: the pre-registered E2 screen alone would have spent
≈ 40 GPU-h on one seed per arm plus fixed controls (`docs/prereg/E2_screen.md`, owner deviation 2026-12-04 17:55).
Under the policy, H1–H4 and H6 used ≈ 40 GPU-h together (`DECISIONS.md` D-066). Its error rates are partly stated in
the sources and partly unknown.

**What the sources state:**
- **False-positive rate per set:** an arm drawn from the baseline's own distribution crosses 2 × SD on one set with
  probability ≈ 2.3% (one-sided, normal) (`docs/prereg/E2_screen.md` §5). The candidate rule under D-057 needs only one
  of two sets; the sources give no per-arm figure for that rule.
- **T itself is uncertain:** with n = 5 the 95% CI of the SD reaches 0.00158 / 0.00187, about 2.9× the point estimate
  (`docs/prereg/E2_screen.md`, amendment 2026-12-04 04:45; `reports/E0_baseline.md` §3).
- **Paired documents are not enough:** per-document totals paired against seed 0 give tight document CIs (±0.0001),
  but the spread against seeds 1–4 is 0.0002–0.002. The seed band, not the document CI, is the real uncertainty
  (`reports/E2_final.md` §5).
- **Benchmarks cannot resolve arm differences:** with five seeds no benchmark has a seed SD large enough relative to
  its standard error (SD / stderr ≤ 1.00, against 1.39 needed) (`reports/E0_baseline.md` §4). They serve as
  no-regression checks only, now reported as t on 4 df beside z, with the number of comparisons stated (`DECISIONS.md`
  D-066). By H6 there were 40 task × arm comparisons (`reports/handout_2026-12-06.md`, header).
- **Range exceedances are common by chance:** with 5 seeds, a new model falls outside the seeds' [min, max] with
  probability ≈ 1/3 per layer (`reports/h6_a2/h6_note.md`, C-1 section). Standing rule from D-074: treat single-layer
  exceedances as weak evidence everywhere, and read patterns across layers instead.
- **Benchmark path:** exports with modules outside the HF layout are scored through our own model code. On full task
  sets the two paths agree to 0.0002 on the 8-task mean for the 5 seeds (`DECISIONS.md` D-058 follow-up).

**What the sources do not state:** the miss rate (power) of a single-seed screen for a true effect of a given size.

### 4.4 Manipulation checks and pre-checks at both scales

**Result.** Cheap checks run before or beside an arm decided whether its verdict tests the idea. They kept one arm
from running (H5), changed what two verdicts mean (H3, H6), sent one construction to the owner before launch (S2),
and informed the choice of the S1 screen over a full E5 screen (`reports/handout_2026-12-06.md` §9).

| Check | When | Outcome | Source |
|---|---|---|---|
| **S-b**: zero the DeltaNet decay in layers 1–3, at **2.5B and 10B** | before H5 | passes at 2.5B (0.07), fails at 10B (0.27): H5 not run; early-layer memory use grows ×3.6 with training | `docs/prereg/A_track.md`, note 2026-12-04 19:40 |
| **S-e**: is a unigram prior already learned? | before E5 | yes, at 2.5B (slope 1.11, r 0.84) and stronger at 10B (slope 1.18): E5's fixed prior would duplicate it; the early-speed question went to S1 instead | `reports/E5_precheck_Se.md`; `DECISIONS.md` D-069 |
| **HS-12**: do trained decays converge to a per-layer target? | before an init screen | only layers 1–3, in every seed; HS-12 parked | `reports/hs12/hs12_precheck.md` |
| **C-2** on seed 0 at **2.5B and 10B** | before a register-for-attention swap | no averaging layer at either scale | `reports/a_track/capacity_note.md` |
| **X1** on SmolLM2 intermediate checkpoints | to separate token-count from model-size effects | done: lookahead and influence distance grow with size at equal tokens, not with tokens | `reports/X1_note.md` |
| In-run dose flag (realized vs intended dose) | during H3 | triggered (15 of 19 controller steps outside the band): H3 ran at ≈ 26% of D* in the trunk | `reports/E2_final.md` §4 |
| Protection check | before reading H6 | failed in 16 of 42 heads: H6 not a test of A-2 | `reports/h6_a2/h6_note.md` |
| Step-0 check (loss and gradient norm within 2%) | before S2 | construction as specified fails (+7.2% on 8 sequences); the owner waived it for the VO half; on the full batch the sign was opposite (−16% at step 1) | `reports/headstart/notes.md` |
| Pairing check (decay-branch gradient peak at step 2,045) | every d2.5B arm | passed for every d2.5B arm | `reports/E2_final.md` §2.1; `reports/h4_a1/h4_note.md`; `reports/h6_a2/h6_note.md` |

Running pre-checks at two token counts mattered once: S-b would have passed at the 2.5B screening scale alone.

### 4.5 Head-start round: methods notes

From the S1 / S2 round (`reports/handout_2026-12-06_eve.md` §2; `reports/headstart/notes.md`):
1. **A step-0 check on 8 sequences is noisier than a 2% tolerance.** For S2 it did not predict even the sign of the
   full-batch gradient-norm difference (+7.2% on 8 sequences; −16% at step 1 on the full batch). A step-0 rule should
   use the full first batch (256 sequences) or several batches.
2. **An abort watcher is cheap and should guard every non-baseline initialization or new module.** It runs on the
   Spark, reads only the new log bytes, and on a preregistered rule stops the watchdog, then the job, then the VM
   (`scripts/hs_abort_watch.py`). It never fired.
3. **Small initialization changes relocate circuits.** S1 and S2 both lost seed 0's layer-12 induction head, and S2
   moved its induction heads to layers 16, 20 and 24 with no change in loss. Circuit-placement comparisons need a seed
   band, not a single baseline seed.
4. **A head start is read late.** S1's lead lasted about 75 steps and turned into a small cost by 1B tokens. A
   decision at step 1,000 (not earlier trunk points) was the right design.

---

## 5. What is still open

### 5.1 Pending

| Item | State | Source |
|---|---|---|
| **R1** blind head-reading study | ground truth sealed; the reader was not started; **parked** (not started by Monday 2026-12-07, as ruled) | `DECISIONS.md` D-048, D-066, D-071 D5, D-074 Q7 |
| EJ secondary measures | the N7 parts ran and are consistent with the call (ρ 0.25–0.29; `reports/EJ_baseline_verdict.md`, secondary addendum); the eigenvalue-split ranges and operator-statistic CIs are not implemented (new code; none changes the call) | `DECISIONS.md` D-063, D-066 |
| H6 paired X5 differences | not run (optional, ≈ 50 min of Spark; needs seed 0's per-document curves) | `reports/h6_a2/h6_note.md` |
| Kernel check K-1′ (lookahead in A1's setting, RFF and MLP readouts) and K-3 depth fingerprints of the intervention exports | **done 2026-12-08:** K-1′ inconclusive by its rule, no nonlinear lookahead (§2.2); fingerprints descriptive: S1's final step is 5.4 × larger, not smaller, though its final state no longer encodes the prior; H4 and H6 are inside the seed band, each with one structured departure (H4 at its register's entry step 14 → 15, H6 at the first DeltaNet steps). F1: the large final step forms mostly in the decay (seed 0: 40.2 → 130.8 from the 2.0B trunk to 2.5B decayed, 18.7 → 40.0 from 8B to 10B), and it also shrinks with training (130.8 at 2.5B decayed, 40.0 at 10B decayed); each decay multiplies it 2–3 ×, so fingerprints compare within one LR phase | `reports/kernel_checks.md`, `reports/kernel_checks_k1p_note.md`; `docs/prereg/kernel_checks.md` amendments 3–4 |
| Training checkpoints | the E2 pilot's rolling checkpoints were deleted (D-075). The closed arms' 12 checkpoints (H1–H4, H6 trunks and d2.5B ends, S1, S2) were deleted on 2026-12-07 after a clean export check, to make room for the swe_llm runs (D-079). Every export and every baseline milestone is kept | `DECISIONS.md` D-075, D-079 |

X1 (done, `reports/X1_note.md`): the SmolLM2 intermediate branches use RoPE θ 1e4 and 2,048 positions, while the
released final models used θ 1e5 and 8,192 positions after a long-context stage. Trends within a series are clean;
comparisons with the finals include that stage (`DECISIONS.md` D-064).

### 5.2 Not tested

- R2-A at its intended trunk dose; the E2 controls (MTP-matched, shuffled target); k = 1-only future-state targets;
  E2-PC (H9) (`reports/E2_final.md` §4).
- A valid test of A-2 (protected slow heads with control over overwriting, e.g. key orthogonality or a much lower β).
  Closed with no redesign (`DECISIONS.md` D-071 D4; `reports/handout_2026-12-06.md` §2.2).
- A-3 (H5) (`DECISIONS.md` D-059).
- E5's frequency-prior screen at 2.5B (`DECISIONS.md` D-071).
- Whether S1's small cost at 1B persists to 2.5B (`reports/headstart/notes.md`).
- EJ's learned-field half (`DECISIONS.md` D-062).

### 5.3 Backlog

- **Long context (32k).** Protected memory could matter at long context, not at 4k with 7 attention layers
  (`reports/h6_a2/h6_note.md`). Long context is also on the backlog for the register (`DECISIONS.md` D-071 D3, D4).
- **Capacity-starved regimes:** small models trained on many tokens per parameter, where the register line may still
  matter (`docs/prereg/A_track.md`, closing note 2026-12-06; `reports/handout_2026-12-06.md` §4.3).
- **Initialization timescales (HS-12):** parked. A narrow form (fast decay in layers 1–3 at init) is well defined but
  has a small expected effect. A long-tailed decay init, with some near-persistent heads as in Qwen3.5, is a separate
  idea close to A-2 (`reports/hs12/hs12_precheck.md`; `DECISIONS.md` D-071).
- **E8 guidance from E7:** train consistency scorers with entity- and number-swap negatives; do not carry the tested
  trajectory features (`reports/E7_phaseB.md`).

### 5.4 Limits of the evidence

- **Scale:** every intervention ran at 2.5B tokens (S1 at 1B) on a 476.7M-parameter model, with 4,096-token
  sequences. Results at 10B rest on seed 0 alone (`reports/E0_baseline.md` §3).
- **Single seed per arm:** no arm was replicated, because none was a candidate (§1.4).
- **Linear analyses:** the lookahead, dynamics and source probes are linear, mostly in whitened 256-dimensional
  coordinates. The μ_doc share in raw coordinates was not measured (`reports/A1_two_timescale.md` §8).
- **Stable-phase checkpoints exist for seed 0 only,** so the decay-localization correction and the N8 opening
  analysis are single-model for our architecture (`reports/A1_two_timescale.md` §6).
- **Contamination:** probe_id comes from corpora in SmolLM2's training data; cross-model claims rest on probe_ood
  (`reports/A1_two_timescale.md` §5.7).
- **Unexplained, inside noise:** H4's bpb gain is largest where its gate is lowest (the document start)
  (`reports/h4_a1/h4_note.md`); the residual source-probe accuracy rebounds at position 511
  (`reports/A1_two_timescale.md` §2.6).

---

## 6. Index of detailed reports

| Topic | Report |
|---|---|
| Decision log (every non-trivial choice, owner answers) | `DECISIONS.md` |
| Baseline, noise floor, G0 | `reports/E0_baseline.md`, `reports/E0_tables.md` |
| Representation geometry, G1, X1–X5 | `reports/E1_geometry.md`, `reports/E1_tables.md` |
| Two timescales, opening, influence, cross-model (N7–N10) | `reports/A1_two_timescale.md` |
| Baseline dynamics verdict (EJ) | `reports/EJ_baseline_verdict.md` |
| Contextual displacement (E4) | `reports/E4_displacement.md` |
| E5 pre-checks (S-e) | `reports/E5_precheck_Se.md` |
| E2 future-state screen (H1–H3) | `reports/E2_final.md`; preregs `docs/prereg/E2_screen.md`, `docs/prereg/E2_round2.md` |
| A-track (H4, H5, H6) | `reports/h4_a1/h4_note.md`, `reports/h6_a2/h6_note.md`; prereg `docs/prereg/A_track.md` |
| Capacity checks C-1, C-2 | `reports/a_track/capacity_note.md`, `reports/a_track/capacity_checks.md` |
| HS-12 pre-check | `reports/hs12/hs12_precheck.md` |
| Head-start screens (S1, S2) | `reports/headstart/notes.md`, `reports/headstart/fingerprints.md`; prereg `docs/prereg/headstart_screens.md` |
| Kernel checks (K-1, K-1b, K-2, K-3, K-1′, K-3 fingerprints; addendum 2026-12-08) | `reports/kernel_checks.md`, `reports/kernel_checks_planner_report.md`, `reports/kernel_checks_k1p_note.md`; prereg `docs/prereg/kernel_checks.md` |
| TE readout, all arms | `reports/te_summary.md` |
| Energy reranking (E7) | `reports/E7_phaseB.md`; prereg `docs/prereg/E7.md` |
| Planning handouts (summaries) | `reports/handout_2026-12-04_pm.md`, `_2026-12-04_eve.md`, `_2026-12-05.md`, `_2026-12-05_eve.md`, `_2026-12-06.md`, `_2026-12-06_pm.md`, `_2026-12-06_eve.md` (closing) |
| One-page index of every report and decision record | `reports/README.md` |
| Agent checklist and standing rules | `docs/agent_checklist.md` |

---

## 7. Program closed at this scale

**Status of every line** (476.7M parameters, 4,096-token context, ≤ 2.5B tokens per arm):

| Line | Arms | Outcome | Closed by |
|---|---|---|---|
| E2: future-state auxiliary losses | H1, H2, H3 | negative; neutral; neutral (flagged: H3 ran at ≈ 26% of its trunk dose) | D-066, D-071 |
| A-track: architecture | H4, H6 (H5 not run) | neutral, used but redundant; negative and not a valid test | D-059, D-071 D3–D4 |
| Head-start screens | S1, S2 | small cost; neutral | D-073, D-076 |
| Gated analyses | E4, E7 | G4 fails; G6 fails (E8 parked) | D-066, D-074 |
| Blind study | R1 | not started; parked | D-074 Q7 |

No arm reached candidate status, so no replication (H7) or 10B confirmation (H8) ran.

**Backlog directions** (named in the closing handout; not costed). Each lists what would test it, the evidence for and
against, and the condition under which it re-enters:

| Direction | What it would test | Evidence for | Evidence against / risk | Re-entry condition |
|---|---|---|---|---|
| **Long context** (e.g. 32k) | whether protected or slow memory (A-2 with real protection) and a context register (A-1) matter once the context far exceeds what 7 attention layers cover cheaply | H6's retention showed only as a small shift of influence to the far past at 4k; H4 was redundant at 4k; in X1, SmolLM2's long-context stage raised the μ_doc share (+0.007 / +0.009) | our models never saw > 4,096 positions; needs a long-context continuation recipe and data; A-2 still lacks a design that controls overwriting | a long-context continuation recipe and data exist, and A-2 has a design that controls overwriting (key orthogonality or a much lower β) |
| **Capacity-starved regimes** (smaller models, more tokens per parameter) | whether the register or head starts help when the model cannot afford to build the structure itself | X1: lookahead and influence range grow with model size, not tokens, so a smaller model has less of both; SmolLM2-135M at 2T tokens is an external reference | needs a smaller TCELM configuration and its own seed band (5 seeds) | a smaller configuration with a 5-seed noise floor is approved |
| **Initialization timescales** (HS-12) | whether initializing the DeltaNet decay distribution (narrow: fast layers 1–3; wide: Qwen3.5-like spread) saves training at short budgets | at 2.5B the decay parameters barely move from init outside layers 1–3 | H6: overwriting, not decay, limits memory; S-b: layers 1–3 matter little | a cheap S1/S2-type screen (≈ 3 GPU-h) is wanted, or a long-context line opens (the wide form belongs there) |
| **E8** (consistency scoring) | a consistency scorer trained with entity- and number-swap negatives | E7's head detects machine text and transfers across generators | E7's trajectory features hurt; G6 (E8's trigger) failed | a scorer design with T6-style negatives in training |
| **Untested arms** | R2-A at its intended dose, E2 controls, k = 1-only targets, E2-PC (H9), A-3 (H5), E5's prior screen, S1's cost at 2.5B | §5.2 | each line's verdict at this scale is neutral or negative | only inside a regime above (long context, capacity-starved) where the line's premise is plausible |

**What carries forward** to the next projects in this repository (the swe_llm models, D-077 onward):
- the protocols: decay branches, per-document bpb, D-057 single-seed screening, the TE and byte-TE readouts;
- the cautions: §4.3–§4.5, and `docs/methods_for_swe_llm.md` on the `swe` branch;
- the tooling: dose calibration, abort watcher, export checks, the compatibility check.
