# TASK: Roadmap after the results digest: now, next, later, much later

**Audience:** the Claude coding agent working in this repository.
**Owner:** the user. Questions and stop-reports go to the owner.
**Context:** written after review of `reports/digest_2026-12-04.md` and its figures. Everything in the earlier TASK documents and the E2 decision file stays in force.

**What this document does:**
1. Adds the **NOW** items (section 2): small fixes and pre-registrations that must land before the E2 screen or the R1 reader, plus new Spark analyses that strengthen the descriptive findings.
2. Records **NEXT / LATER / MUCH LATER** items (sections 3–5) with their triggers and design notes, so they can be queued along the way without re-deciding the design. **Nothing in sections 3–5 runs without its trigger, and H100 items also need the owner's approval.**

---

## 0. Why: the working picture from E1 (for context)

1. **Two timescales.** Late-layer states ≈ a slowly varying, document-specific context plus fast, quickly decorrelating local fluctuations. The evidence:
   - The F3 gain is flat in k from 4 to 16.
   - A causal running mean beats the current state for k ≥ 4; the state's increment is ≈ +0.007 at k = 8 and ≈ 0 at k = 16.
   - The Markov residual grows from 0.23 (k = 2) to 0.92 (k = 16).
   - A₁'s eigenvalues form two populations: slow real ones (≈ 0.5–0.95) and fast complex ones (|λ| ≈ 0.3–0.5).
   - The rotation lives in the fast part.
2. **Learned early, then flat.** Future-state predictability saturates within 1B tokens, is stable through 10B and the decay, and is seed-robust.
3. **Division of labor in the hybrid.**
   - DeltaNet memory is short and **overwrite-dominated**: effective half-lives ≤ ~60 tokens, while decay-only half-lives reach ~340. Layers 1–3 are memoryless.
   - The attention layers have no sink or previous-token heads.
4. **A mid-depth transition** (layers ~15–20): the lowest cross-seed CKA, and a sharp drop in rotational share.
5. **The X5 "decay localizes influence" surprise is a threshold artifact.** The top-layer curves plateau near 0.5. Influence rises again at 128–256 tokens back, near the document start.

E2's long horizons therefore mostly target context the model already carries. The items below test the picture more rigorously, and aim new interventions at what next-token training does *not* already learn.

---

## 1. Placement in the existing queues

- **P0 stays as it is:** the s4 insertion, final E1/E0, and the E2 launch-readiness message. The pilot and the screen follow the E2 decision file.
- **The new items** slot in as listed in section 2.6. CPU-only items run alongside anything.
- **Spark GPU rule unchanged:** one job at a time, memguard, 75% cap, stages of ≤ ~1 h.

---

## 2. NOW

### 2.1 E2 screen: additions before launch (CPU; part of the pre-launch amendment)

**N1. Realized-dose logging** (pilot and every screen run). At each monitor step (every 250 steps), log:
- the realized gradient ratio `λ · |∇aux| / |∇CE|`, computed on the **global-batch mean gradients** (the gradient the optimizer actually uses), at the backbone parameters;
- the same ratio per parameter group (tied embedding, layers 1–28, other).

**Report per run:**
- the dose trajectory;
- its mean over the stable phase and over the decay phase.

**Dose flag (reported, not stopping):** any run whose realized ratio exceeds 0.5 on more than 10% of monitor steps. The dose-response analysis uses **realized** mean doses, as well as the nominal multipliers.

**N2. MTP parameter-group breakdown before run 1** (already queued). Decision rule:
- If MTP's ratio on layers 1–28 differs by more than ×1.5 from what its total-ratio weight implies, re-match the MTP weight on the **layer** ratio: `w = λ_ref · r_FS,layers / r_MTP,layers`.
- Otherwise keep 0.0239.
- Record the rule and the numbers in a dated note to the amendment.

**N3. Paired analysis** (pre-registered secondary; promotion uses the primary rule unchanged).
- **Per document:** for each E2 run, the per-document bits-per-byte difference against each baseline seed's decayed 2.5B model on identical documents (`val_fwe_clean`, `val_web_raw`). Report the mean paired difference with a document-bootstrap CI, per seed and pooled.
- **Per step, descriptive:** the training-loss difference against the baseline seeds on the shared batches (the data order is identical; the hardest batches coincide across seeds).

### 2.2 E2 round 2: pre-register now, before any screen result (CPU)

Write `docs/prereg/E2_round2.md` and commit it **before the first screen run finishes.**

**Rationale:** E1 shows that round-1 targets at k ≥ 4 mostly encode the slow document context the model already has. Round 2 removes it from the targets, so the auxiliary loss can only be satisfied by genuine lookahead.

**Definitions,** in the round-1 target space (centered, RMS-normed layer-24 states, fixed orthonormal P), *before* L2 normalization:
- `y_t = P c_t`;
- running mean `m_t = γ · m_{t−1} + (1 − γ) · y_t`, causal, reset at document start, stop-gradient, γ = 0.95 (X2's choice for long horizons);
- **R2-A, next-block residual (primary):** target `normalize(mean_{j=1..16} y_{t+j} − m_t)`;
- **R2-B, per-offset residual (secondary):** targets `normalize(y_{t+k} − m_t)`, k ∈ {2, 4, 8}, equal weights;
- predictions come from the same head design as round 1; loss `1 − cos`; pairs masked unless the whole block or offset lies in the same document.

**Dose:** calibrate λ for R2 with the same method as round 1, at a realized ratio of 0.07.

**Runs:** R2-A at λ_ref; R2-B at λ_ref. d2.5B protocol, seed 0.

**Comparison:** the 5-seed baseline and the round-1 controls (MTP-matched, shuffled-target). If an R2 variant meets the promotion rule, run its **own shuffled-target control** before promotion.

**Trigger:** **run after the round-1 screen, whatever its outcome.** This is what makes round 2 a pre-planned test and not a rescue. About 16 GPU-h, plus 8 if the shuffled control is needed. **Owner approval of the hours is required when the screen ends.**

### 2.3 Fixes to analysis and pre-registration (CPU)

**N4. R1 scoring fix (before the reader runs).** The ground truth has no sink and no previous-token heads. Amend `docs/prereg/R1.md` (dated):
- macro-F1 is computed over the classes **present** in the ground truth;
- the reader's predictions of absent classes still count: they are errors for the true class's recall, and the total number of absent-class predictions is reported separately.

State in the amendment that you know the class counts and the reader doesn't, and that no threshold was changed.

**N5. EJ reporting amendment.**
- Keep the pre-registered verdict on ρ(A₁ − I).
- Add as **mandatory accompanying measures**: ρ(A₁); the split of eigenvalues into real slow (|Im λ| ≤ 0.05) and complex fast populations, with their counts and magnitude ranges; and the oracle-context decomposition (N7).
- Explain the identity-term caveat: weak predictability makes J ≈ −I, which is symmetric, and that contraction contributes to a low ρ(J).
- For the E2 half of EJ, apply the same measures to the learned field.

**N6. Replace the X3 "slow share" metric** (the eigenvalue-threshold definition can't capture document-specific context) with the oracle decomposition from N7. Keep the old numbers in the report, marked superseded.

### 2.4 New Spark analyses (GPU)

**N7. Direct test of the two-timescale model.**
- **Oracle context:** `μ_doc` = the mean of the document's whitened projected states over its 512 tokens. It's non-causal and for analysis only. **Residual:** `e_t = z_t − μ_doc`.
- **Per layer (4, 8, 12, 16, 20, 24, 28), measure:**
  - (a) the variance share of μ_doc vs e;
  - (b) the autocorrelation of e vs lag (decorrelation length);
  - (c) X3 on e: A₁, ρ(A₁ − I), ρ(A₁), eigenvalues, Markov consistency;
  - (d) where the eigenvalue populations go: do the slow real eigenvalues vanish and the complex ones persist in the residual dynamics?
  - (e) F3 and X2 on residual targets: genuine lookahead from s_t vs from the running mean.
- **Models:** `s0_init`, `s0_2.5B_d`, `s0_5B_d`, `s0_10B_d`, `s1/s2/s3_2.5B_d`.
- **Also report:** the variance share of μ_doc at layer 28 across 2.5B → 10B. E1 suggests the last layer becomes more context-dominated with training.
- **Prediction to test:** the context share rises with depth; the residual decorrelates within ~2–4 tokens, is closer to first-order Markov, and carries the complex (rotating) eigenvalues.

**N8. Document-opening anchoring.** On 500 documents from `probe_id` (and 300 from `probe_ood`):
- **Perturbation:** replace the **first 16** (and separately the first 32) tokens with the same-length opening of another document. As a control, replace a **same-length span at positions 200–215** (and 200–231).
- **Measure at positions 300–511:**
  - cosine distance of late-layer states (layers 20–28) to the unperturbed run;
  - change of the running mean m_511;
  - change of per-token loss.
- **Also:** attention mass from positions 300–511 onto positions 0–31, per attention layer and head. This feeds into R1 as well (don't expose it to the reader).
- **Models:** `s0_10B_d`, `s0_2.5B_d`.
- **Question:** is the slow context anchored in the document's opening? (Related: the X5 influence uptick at 128–256.)

**N9. X5 threshold-free summary** (CPU, from the stored curves; recompute only if per-distance values weren't kept).
- **Measures:** the mean influence distance `Σ_k k · I(k) / Σ_k I(k)` over k ≤ 256; the normalized area under each curve; a plateau flag (|I − 0.5| < 0.1 over ≥ 2 consecutive grid points).
- **Re-evaluate** the "decay localizes influence" claim with these, and say plainly whether it holds.
- **Report the far-distance uptick separately:** its size, the layers it appears in, and whether it tracks distance to the document start.

**N10. Cross-model replication** (downloads approved by the owner; record licenses).
- **Models:** SmolLM2-135M, SmolLM2-360M, SmolLM2-1.7B (pure attention, same tokenizer), and the smallest available Qwen3.5 dense hybrid (plus the next size up if it fits under the memory cap).
- **Data:** the same `probe_id` / `probe_ood` documents, re-tokenized where the tokenizer differs.
- **Use `probe_ood` as the primary set for cross-model claims.** It's a newer crawl, so it's less likely to overlap SmolLM2's training data. Report `probe_id` too, with a contamination note.
- **Measures:** X2, X3 (both ρ measures, eigenvalue populations, Markov), X5 (with N9's metrics), N7, N8. For hybrids also X4 (verify the gate formulas against each model's implementation first, as in J3).
- **Layers by relative depth:** 0, 0.25, 0.5, 0.6, 0.75, 0.86, 1.0 (nearest layer).
- **If** a model family publishes intermediate training checkpoints, add X1 on them; otherwise skip X1.
- **Question:** do slow-context dominance, the eigenvalue split and symmetric late dynamics hold across scale and architecture? Does genuine lookahead (N7e, X2's [s; m] − m) grow with model size?

**N11. E7 V2: context-compatibility features** (before phase B training starts; dated amendment to `docs/prereg/E7.md` if it's already committed). Add to V2:
- `cos(mean z over the candidate block, m_t)`;
- the distance between the candidate block's mean z and the **running-mean-based future prediction** (X2's ridge from m_t, layer 24, k = 8);
- the change in m when the candidate block is appended.

Expectation: these separate the "wrong place" (T5) and "similar document" (T3) negatives.

### 2.5 Outputs of the NOW items

- The amendments (N1–N5, N11) are committed before the runs they affect.
- **N7–N10:** a new report `reports/A1_two_timescale.md`, with metrics in `reports/A1_metrics.json` and figures `A1_variance_share_by_depth.png`, `A1_residual_autocorr.png`, `A1_eigen_split_{model}.png`, `A1_opening_anchoring.png`, `A1_cross_model_{measure}.png`. (A1 = "analysis track 1", not an experiment number.)
- **E1 report:** the updated X3 slow-share section (N6) and X5 section (N9).

### 2.6 Order on the Spark (GPU work; CPU items run in parallel)

1. P0 as already defined (s4 E1 pass, finals, readiness message).
2. Items already in P1: R1 ground truth (done), E7 phase A, E4.
3. **N7** (~3 h) → **N8** (~2 h) → **N10** (~8–12 h including downloads; stages ≤ 1 h).
4. P2: E7 phase B (with N11 in place), then reports; the R1 reader on the owner's approval (with N4 in place).

---

## 3. NEXT: queue when the trigger fires

| ID | Item | Trigger | Platform / cost | Notes |
|---|---|---|---|---|
| X-1 | EJ verdict | Screen finished (learned-field measures available) | Spark/CPU | With N5's accompanying measures |
| X-2 | E2 round 2 (R2-A, R2-B) | Screen finished, any outcome | H100 ~16–24 GPU-h; **owner approval** | Pre-registered in 2.2 |
| X-3 | E2 confirmation: winner(s) × 2 seeds at 10B, plus extending baseline seeds 1–2 to 10B | A variant promoted (round 1 or 2) | H100 ~120 GPU-h; **owner approval** | Extension from the 4.0B checkpoints (reserved) |
| X-4 | Iso-FLOP baseline (1.25× tokens) | Run 6 (EMA) beats run 3 | H100 ~10 GPU-h; **owner approval** | Required before promoting run 6 |
| X-5 | E5 frequency-prior screen (4–5 variants at 2.5B) | After the E2 screen (and round 2) | H100 ~30–40 GPU-h; **owner approval** | Hook and counts ready |
| X-6 | R1 reader session (conditions A and B) | Owner approval of the reader budget; N4 committed | Separate agent session | Then score and report |
| X-7 | E7 → E8 decision | E7 phase B report: G6 verdict | — | E8 only if G6 passes |
| X-8 | E3 velocity vs state | An E2 variant promoted | H100 ~16 GPU-h; **owner approval** | Expected null; cheap |
| X-9 | E11-lite faithfulness checks | An E2 variant promoted | Spark | Swap or corrupt predicted states; check the effect on loss and probes |

---

## 4. LATER: design notes (pre-register when the owner wants them queued)

### 4.1 Architecture track: an explicit slow-context channel

**Motivation:** late-layer states spend most of their variance carrying document context. DeltaNet layers learned short, overwrite-dominated memories and leave context to 7 attention layers. Giving slow context its own cheap channel may free residual capacity and lower loss per parameter. It's the simplest form of the blueprint's hierarchical (document-level) state, i.e. E10-lite.

**A-1. Context register (primary):**
- **Read:** the layer-14 output (pre-norm), RMS-normalized, projected `W_in: 1024 → 6 × 64`.
- **Memory:** a bank of 6 parameter-free causal EMAs with fixed half-lives {16, 32, 64, 128, 256, 512} tokens (γ = 2^(−1/h)), one per 64-dim group, reset at each document start. Implement as a scan, or with a fixed-decay linear-attention kernel; verify it against a naive loop (test).
- **Write:** `W_out: 384 → 1024`, times a sigmoid gate computed from the current residual state, added once to the residual stream at the input of layer 15.
- **Parameters:** ≈ 0.8M.
- **Control (A-1c):** the identical module with all γ = 0 (no memory; the register is just the current projected state). That isolates memory from extra parameters.
- **Protocol:** d2.5B, seed 0, against the 5-seed baseline, using the promotion-rule thresholds.
- **Measures:**
  - bits per byte;
  - X2 at layers 20–28: does the gap between the state and the running mean close?
  - X5: does influence on distant tokens shift away from attention layers?
  - attention-mass changes;
  - gate statistics.

**A-2. Slow DeltaNet heads (alternative):**
- In every DeltaNet layer, constrain heads 6–7: decay half-life ≥ 256 tokens (fixed `A_log`, `dt_bias`), write strength capped at β ≤ 0.1, everything else unchanged.
- Verify with X4 that the constrained heads keep long memories.
- Same protocol and measures as A-1.

**Cost:** ~8 H100-hours per run (A-1, A-1c, A-2, ≈ 24 GPU-h). **Owner approval needed.** Write `docs/prereg/A_track.md` before any run.

### 4.2 Other later items

- **E2 option C** (a shared projection trained by the prediction loss, with a collapse guard). Only if round 1 or 2 shows a signal.
- **Jacobian regularization of the E2 predictor.** Only if the monitor shows predictor instability in promoted variants.
- **E4 follow-ups** (if G4 passes): displacement features as additional E7 inputs; displacement in the analysis track across models.
- **Weight-space track:**
  - M1: circuit seeding at init (~1B-token runs);
  - M2: diagnose-and-repair at the 4B checkpoint;
  - P1: planted-fact unlearning (needs a mid-training branch with the planted facts);
  - P2: backdoor audit (needs fine-tuned copies).

  Each needs its own pre-registration and the owner's approval.
- **Myopic-training test of pre-caching** (gradients blocked to past timesteps, Wu et al. style), adapted to the DeltaNet recurrence. A direct measure of how much next-token training produces lookahead in a hybrid. About 8 GPU-h plus engineering.
- **Spark platform-equivalence run** (declined for now). Revisit if the Spark should run screens (e.g. E5 variants).

---

## 5. MUCH LATER: long-term backlog

| Item | Precondition |
|---|---|
| E6 relation-conditioned field | An SFT stage and paired transformation data |
| E8 latent refinement (with the decode-cycle Jacobian manifold check) | G6 passes; EJ informs the field design |
| E9 multiple basins | E7/E8 working; prompts with annotated multiple valid continuations |
| E10 full hierarchy (sentence and paragraph planning) | A-track results; long-form evaluation |
| E12 scaling of promoted components (1–2B parameters) | Promoted components; major budget decision |
| Long-context stage (32k) + `val_long` evaluation | Baseline at 32k; relevant if the A-track or E10 proceeds |
| Efficiency: replace memoryless DeltaNet layers 1–3 with cheaper ops; attention placement and ratio ablations | Model-design interest (outside the TCELM question) |
| Fast-mode semantics: project states onto the complex eigenmodes; test alignment with syntax (clause and phrase boundaries) | N7 confirms the eigenvalue split |
| E7 negatives that need generation (paraphrases as alternative valid continuations, wrong-question answers) | An instruction-capable model |
| Independent replication of any winner in nanochat | A promoted, confirmed component |

---

## 6. Standing rules (reminder)

Every rule from the earlier TASKs and the E2 decision file applies:
- one variable per comparison;
- decayed models only;
- pre-registration before results;
- controls in every experiment;
- matched and stated compute;
- all training comparisons on the H100;
- coordinates stated for every dynamics claim;
- negative results reported as results;
- full provenance;
- spending only within approved caps.

**New:** any finding first observed in one model (seed 0) is labeled **single-model** until N7/N10 or the seeds confirm it.

---

## 7. Deliverables of the NOW section

| # | Deliverable |
|---|---|
| A-E2 | Dated amendment with N1 (dose logging), N2 (MTP rule and numbers), N3 (paired analysis), committed before the screen |
| R2 | `docs/prereg/E2_round2.md`, committed before the first screen run finishes |
| PRE | Dated amendments for N4 (R1 scoring) and N5 (EJ reporting) |
| A1 | N7–N10 results in `reports/A1_two_timescale.md`, metrics and figures; the updated E1 X3/X5 sections (N6, N9) |
| E7 | N11 features in place before phase B, with the amendment |
| DL | `DECISIONS.md` entries for the choices this document leaves open (model versions for N10, kernel choice for the EMA test in 4.1 if prototyped, perturbation sampling in N8) |
