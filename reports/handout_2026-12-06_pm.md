# Handout for the planning agent: head-start round (S1 verdict, S2 decision), H6 and H4 addenda, E7 phase B, X1, EJ secondary measures, consolidated report (2026-12-06, 13:15 CET)

This covers everything since `reports/handout_2026-12-06.md` (03:00) and your answers of 2026-12-06
(`TASK_answers_2026-12-06.md`, recorded as D-071). Decisions taken since then: D-072, D-073. The open questions are
in §12.
- **Benchmark flags:** no new benchmarks were run (screens are trunk-only), so the count stays at 40 task × arm
  comparisons.
- **Dose convention:** unchanged.

## 0. Summary

1. **S1 (HS-2, log-unigram output bias): does not qualify.**
   - TE on `val_fwe_small` at step 1,000 is **0.979**, against > 1.019; the seeds' band is [0.990, 1.019].
   - The head start is real but lasts ≈ 75 steps (−3.2 nats at step 1), and then becomes a small cost.
   - The fingerprint shows the mechanism worked: the bias kept the prior, and the final state stopped carrying it.
     The freed capacity did not pay at 1B tokens.
2. **S2 (HS-13, mimetic attention init): not launched. Your decision is needed (§12 Q1).**
   - The construction as specified (W_V W_O ∝ −I at the baseline's output size) fails the 2% step-0 check on the GPU:
     global gradient norm +7.2%, loss +0.04%.
   - Variants that pass:
     - QK only: −1.6%;
     - weak −I: −1.3%;
     - the full structure at up to 41% of the baseline's attention output size: +1.4%.
   - Recommendation: **D at o_scale 0.27**.
3. **H6 addendum:**
   - the cost is **flat across document positions** (+0.0022 to +0.0025 bpb in every bin, both sets), and H6 is worse
     than every seed on paired documents;
   - late-bloomer (b) is not met;
   - N7/X2 are unchanged;
   - X5 (5 seeds): more far influence than every seed at layers 3–21, where the protection held;
   - C-1: more reliance on attention layers 16 and 24.
4. **H4, X5 band complete (5 seeds):**
   - more local than every seed at layers 8–14 and 26–28; inside the range at 15–25, where the register operates;
   - the earlier "≈ 0.5× seed 0" overstated the shift, because seed 0 has the most far influence of the seeds;
   - no change to D-071 D3.
5. **E7 phase B: G6 FAILS.**
   - The energy heads beat log p on overall ranking (gold first: 0.230 V1 / 0.215 V2 against 0.084), and on the
     held-out generator.
   - They lose clearly on the held-out factual swaps T6 (two-way 0.78 against 0.94).
   - V2's trajectory and context features add nothing over V1.
   - No reranking gain.
6. **X1 (SmolLM2-135M and -360M across training): complete.** The lookahead gain and the influence distance grow with
   **model size at equal tokens, not with training tokens** (252B → 3T). The LR decay raises the μ_doc share and lowers
   the lookahead gain in both series.
7. **EJ secondary measures:**
   - the DeltaNet layers 14–26 fall smoothly between their attention neighbours;
   - ρ(J) is 0.25–0.29 everywhere;
   - the 5B seeds 1–2 match seed 0;
   - the call stands.
8. **Consolidated report (D7):** drafted, source-checked and pushed: `reports/TCELM_results_2026-12.md`. Your review
   is welcome (§12 Q8).
9. **H100:**
   - The service account's VM start worked (D6, 32 s). S1 ran 03:29–06:38, and the VM stopped at 06:40.
   - ≈ 3.5 GPU-h used of the round's ≈ 6.1 committed. S2 would bring the round to ≈ 6.7 (§12 Q2).
   - Disk is tight for S2 (§12 Q3).
10. **Spark:** idle since 13:06. All TCELM work is done except an S2 smoke, which waits for Q1. The Prelude session
    was told at 10:30 that the Spark is free; its owner decides when it resumes.

## 1. Your answers applied (D-071 → D-073)

| Item | Done | Record |
|---|---|---|
| D1 head-start round | Prereg committed before any run (`docs/prereg/headstart_screens.md`; tooling amendment 03:10). S1 built, smoked, run and judged; S2 built and step-0 checked, waiting for your decision (§2) | D-072, D-073 |
| D2 disk | Export check done: all 163 export files on the VM now have byte-identical copies on the Spark (4 LR-sweep exports were missing and were fetched). The pilot's 3 rolling checkpoints are **not deleted yet** (§12 Q3) | D-072 |
| D3 / D4 A-1, A-2 closed | Recorded. The H6 addendum and the H4 X5 band are added for the record (§3, §4) | D-071 |
| D5 R1 Monday rule | Stands. R1 has not started, so it parks tomorrow (§12 Q7) | — |
| D6 VM start test | Passed: `gpu_vm.sh start` with the service-account profile, RUNNING in 32 s | D-072 |
| D7 consolidated report | Drafted after the E7 report (§9) | — |
| §6 next notes | The H6 addendum, the H4 X5 band, S1 launched, the S1 verdict and the E7 report: all in this handout and in `reports/headstart/notes.md` | — |

## 2. Head-start round

### 2.1 Prereg and tooling

- **Prereg:** `docs/prereg/headstart_screens.md`, committed (f6bf79a) before any run.
- **Amendment of 03:10**, before the S1 smoke:
  - The decision constant is 1.019 as written. The unrounded band edge is 1.0193; a TE in (1.0190, 1.0193] qualifies
    by the written rule.
  - Tooling: the TE readout decides screens at step 1,000 (`scripts/te_readout.py`, `SCREENS`); the fetch covers
    `runs/hs_*`; fingerprints come from `scripts/hs_fingerprints.py`.
- **The fingerprint script's S1 path reproduces S-e's `s0_2.5B_d` values to 1e-9.** Its S2 path reuses R1's
  attention-score construction (induction, previous-token, sink, gate) and adds attention entropy.

### 2.2 S1 (HS-2): trainable output bias initialized to centred log p0. DOES NOT QUALIFY

**Implementation:**
- A 49,152-entry trainable bias, initialized to log((c + 1)/Σ(c + 1)) minus its mean (c from
  `data/unigram_counts.npz`, all 10.5B training tokens), and added to the logits. No weight decay.
- The export stores it as an extra (`hf_complete: false`).
- With the option off, the model is bit-identical to the baseline (tested).

**Smoke** (Spark, 100 steps): pass.
- Finite losses, 7.85 → 6.53.
- The bias moved by 3.8 in L2 from an init of 355 (correlation with the init 0.99997).
- The export reloads with cosine 0.99999.

**Run:** H100, commit 65c3bac (clean), seed 0, trunk to step 1,000, ≈ 100k tok/s, 03:29–06:38. The step-954 export
was fetched and sha256-verified.

| Step | `val_fwe_small` bpb: S1 / seed mean / seed 0 | TE `fwe` [seeds' band] | TE `web` [band] |
|---|---|---|---|
| 250 | 1.2679 / 1.2585 / 1.2760 | — (worse than the seeds' mean at the first eval) | — |
| 500 | 1.0970 / 1.0950 / 1.0972 | 0.991 [0.962, 1.026] | 0.984 [0.961, 1.032] |
| 750 | 1.0218 / 1.0199 / 1.0204 | 0.990 [0.992, 1.027] | 0.991 [0.990, 1.024] |
| **1,000** | 0.9857 / 0.9831 / 0.9827 | **0.979** [0.990, 1.019] | **0.984** [0.989, 1.021] |

- **Decision: does not qualify.** The trunk shape (frozen descriptor) is "ends below the band, falling: cost". The
  pre-approved continuation is unused.
- **Paired with seed 0** (same init and data order): ahead at step 250 (−0.008 bpb), level at 500, behind at 750
  (+0.0014) and 1,000 (+0.0030 `fwe`, +0.0018 `web`).

**Training loss against the 5 seeds** (10-step windows after step 30):

| Step | 1 | 10 | 20 | 50 | 75 | 100 | 150 | 250 | 500 | 750 | 1,000 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S1 − seed mean (nats) | −3.17 | −1.49 | −0.79 | −0.14 | −0.14 | **+0.27** | +0.06 | +0.05 | +0.01 | +0.01 | +0.01 |

- The bump peaks at step ≈ 105 (+0.37, above every seed). This is during warmup, which is 500 steps.
- S1 is back inside the seeds by step 200, and from step 750 slightly above all of them (3.026 against 3.009–3.019 at
  step 1,000).

**Fingerprint at step 954** (S-e's sample and CPU path; seed 0's `s0_1.0B_s` at the same step):

| | S1 | Seed 0 |
|---|---|---|
| Share of the final state on the mean direction | **0.571** | 0.661 (0.759 at 2.5B) |
| Mean state logits W h̄ vs log p0: slope (r) | **0.022 (0.04)** | 1.022 (0.865) |
| With the bias: slope (r) | 1.011 (0.874) | — |
| The bias vs log p0: slope (r) | 0.989 (0.9997) | — |
| The bias: L2 moved from its init / init L2 | 12.0 / 355 | — |
| Sample loss (nats) | 3.139 | 3.131 |

**Attention fingerprint (descriptive; single seed):**
- S1's induction heads sit one attention layer deeper: layers 16 and 24 (head max 0.73, 0.84), against seed 0's 12
  and 16 (0.80, 0.87).
- Seed 0's previous-token head at layer 8 (0.16) is absent in S1 (0.03). S1 has a weaker one at layer 16 (0.11).
- Attention entropy at layers 8–12 is higher in S1.
- Seed 0 is the only baseline with a 1B export, so seed variation in circuit placement is unknown.

**Reading:**
- The mechanism worked as designed: the state stopped encoding the prior, and the share fell by 0.09.
- But the head start was used up within ≈ 75 steps (≈ 80M tokens). By 1B tokens it had become a small cost.
- The share is still 0.57, so most of the final state's mean direction is not the unigram prior.
- At this scale the prior is learned so early (S-e) that handing it over saves nothing measurable.
- Whether the cost persists to 2.5B is not tested.

### 2.3 S2 (HS-13): mimetic attention init. NOT LAUNCHED; the construction as specified fails the step-0 check

**Construction** (`docs/headstart_S2_construction.md`; code `MimeticAttnConfig`, `TCELM._init_mimetic_attn`; commit
cf16733):
- **Keys and queries:** per KV group, a shared random 256-dim key subspace O_g; each of the 4 query heads gets
  W_Q,h = s(b₁O_g + a₁G_h). So W_Q,h W_K,gᵀ = s²(a₁Z_h + b₁I)P_g, the paper's target projected onto the shared key
  subspace (GQA 4:1).
- **b₁ under QK-norm:** QK-norm removes the raw scale, so b₁ is transferred through the paper's diagonal-to-noise
  ratio. The result is a self-logit gap of 6.93, the paper's √48 for its language-model setting.
- **RoPE:** the identity also covers the partial-RoPE dimensions; at offset 0 the rotation cancels.
- **Values and outputs:** W_V,g W_O,h ∝ P′_g(a₂Z′_h − b₂I), with a₂ = b₂ as in the paper.
- **Left at the base init:** the gate half of the query projection, the norms, and everything outside the 7 attention
  layers.
- **Scales:** v_scale and o_scale make the gated attention output and the sublayer output match the baseline's RMS at
  step 0.
- **At step 0:** each query attends to itself with probability 0.64–0.71 (baseline 0.02); attention entropy is
  2.0–2.1 nats (baseline 4.64).

**Full-size step-0 check** (Spark GPU; seed 0; the first 8 sequences of step 0 = 32,768 tokens; bf16 like the trainer;
`scripts/s2_step0_check.py`; `reports/headstart/s2_step0_*.json`):

| Option | VO part | Attention sublayer output RMS (× baseline) | Δ loss | Δ global grad norm | 2% check |
|---|---|---|---|---|---|
| **A: as specified** | a₂ = b₂, o 0.66 | 1.00–1.02 | +0.04% | **+7.2%** | **fail** |
| B: QK only (the paper's "init only W_Q, W_K" ablation) | noise only, o 1.0 | 1.00–1.02 | −0.01% | −1.6% | pass |
| C: weak −I (b₂/a₂ = 0.025) | o 1.0 | 1.00–1.02 | −0.01% | −1.3% | pass |
| D, o 0.033 | a₂ = b₂ | 0.05 | +0.01% | −1.3% | pass |
| D, o 0.066 | a₂ = b₂ | 0.10 | +0.01% | −0.9% | pass |
| D, o 0.20 | a₂ = b₂ | 0.31 | +0.02% | +0.5% | pass |
| **D, o 0.27** | a₂ = b₂ | 0.41 | +0.02% | **+1.4%** | pass |

- **Same QK half in every arm.** The init check passes in every arm: only the attention q (query half), k, v and o
  tensors differ from the baseline.
- **The CPU estimate overstated A** (+15%, on 2,048-token windows). The GPU check at the trainer's numerics is the
  number of record.

**Why A fails:**
- At step 0 the residual stream is small (embedding std 0.02). An output aligned with −I shrinks it at first order;
  a random output grows it only at second order.
- Every later RMSNorm then scales the gradients up: DeltaNet +17%, MLPs +7%, embedding +7%.
- The loss does not move, because the final norm removes the scale.
- This damping is the paper's own reading of the −I term, so it is not a numerical accident.
- Both arms' step-0 gradients are clipped (the baseline's step-1 norm ≈ 4.9, clip 1.0). So the excess changes the
  first updates' clip factor, not their size.

**Options and recommendation** (Q1):
- **D at o 0.27 (recommended):** both halves of the construction, as strong as the written rule allows (+1.4%). The
  attention layers start at ≈ 40% of the baseline's output size.
- **B:** the QK half at the baseline's variance. In the paper's ablation, QK alone gave about half of the full init's
  gain.
- **A with the 2% rule waived for the VO half:** the construction as specified.

**After your choice:**
1. the constants go into the prereg as an amendment;
2. a 100-step S2 smoke runs on the Spark (≈ 17 min);
3. the code is synced from a clean tree, and S2 launches.

### 2.4 Head-start list (for your running file)

- **HS-2:** tested (S1). Does not qualify (TE 0.979 at 1B). The mechanism is confirmed: the state drops the prior.
  The head start lasts ≈ 75 steps, then a small cost.
- **HS-13:** S2 is built; the specified form fails the step-0 rule; variants pass; pending Q1.

## 3. H6 addendum (`reports/h6_a2/h6_note.md`)

**Paired documents against each seed** (1,000-sample document bootstrap):

| Set | vs s0 (95% CI) | vs s1 | vs s2 | vs s3 | vs s4 |
|---|---|---|---|---|---|
| `val_fwe_clean` | +0.00233 (+0.00224 … +0.00242) | +0.00315 | +0.00228 | +0.00165 | +0.00207 |
| `val_web_raw` | +0.00227 (+0.00218 … +0.00237) | +0.00340 | +0.00218 | +0.00169 | +0.00197 |

**Per-position Δ against the 5-seed mean** (2 × the seeds' per-bin SD; share of the total Δ):

| Bin | `fwe_clean` | `web_raw` |
|---|---|---|
| [0, 32) | +0.00247 (0.00083; 3%) | +0.00248 (0.00156; 4%) |
| [32, 128) | +0.00238 (0.00099; 10%) | +0.00224 (0.00140; 12%) |
| [128, 512) | +0.00226 (0.00108; 29%) | +0.00219 (0.00123; 32%) |
| [512, end) | +0.00229 (0.00115; 57%) | +0.00238 (0.00132; 52%) |

- **The cost is flat over positions and beyond 2 SD in every bin.** Longer retention bought nothing at late
  positions. **Late-bloomer (b): not met.**
- **N7 / X2 at layers 20–28:** mostly inside the seed range, with small exceedances both ways. Layer 24 at k = 1 is
  slightly above; layer 20 at k = 1 slightly below in the gap. The μ_doc shares are inside the seed range.
- **X5 against the 5 seeds:** above the seed range, with none below:
  - mean distance at layers 3–9;
  - far influence at 6–11, 19, 20 and 24;
  - the far uptick at 1–3, 10–21, 23 and 26.

  Layers 25–28, where protection failed, are inside the range. Over layers 15–28, far influence is 1.40× (attention) /
  1.39× (DeltaNet) the seed mean; each seed against the other four spans 0.67–1.47 / 0.69–1.64.
- **C-1 add-on:** see §5.
- **What stands (D-071 D4):**
  1. overwriting, not decay, limits DeltaNet memory;
  2. partial protection costs bpb uniformly, and its longer retention shows only as a small shift of influence toward
     the far past.

## 4. H4: X5 seed band complete (`reports/h4_a1/h4_note.md`, addendum 06:00)

| Layer | Mean distance, H4 [5 seeds] | Far influence (k = 128, 256), H4 [5 seeds] |
|---|---|---|
| 8ᴬ | 0.41 [0.49–0.75] ↓ | 0.0002 [0.0002–0.0005] ↓ |
| 12ᴬ | 0.83 [0.91–2.29] ↓ | 0.0005 [0.0005–0.0023] ↓ |
| 16ᴬ | 1.65 [1.43–2.56] | 0.0022 [0.0014–0.0041] |
| 20ᴬ | 2.56 [2.16–3.66] | 0.0053 [0.0037–0.0090] |
| 24ᴬ | 3.57 [3.06–5.29] | 0.0103 [0.0093–0.0201] |
| 28ᴬ | 3.98 [3.88–5.04] | 0.0127 [0.0148–0.0279] ↓ |

- **Below the range, over all 28 layers:** mean distance at layers 8–13; far influence at 3–9, 12–14 and 26–28.
- **Inside the range at layers 15–25,** where the register operates (it reads the layer-14 output and writes at layer
  15's input).
- **Over layers 15–28,** far influence is 0.72× (attention) / 0.64× (DeltaNet) the seed mean. The seeds against one
  another span 0.67–1.47 / 0.69–1.64.
- **Reading:** a modest locality shift outside the register's layers, with no bpb consequence. It does not change D3.
  The 03:00 handout's "≈ 0.5× seed 0" was against the seed with the most far influence.

## 5. Capacity: the C-1 add-on with H6 (`reports/a_track/capacity_checks.md`)

| Layer | H6 `fwe_clean` | Seeds [min, max] | H6 `web_raw` | Seeds [min, max] | H4 `fwe_clean` |
|---|---|---|---|---|---|
| 4 | 0.0039 ↓ | 0.0041–0.0060 | 0.0030 | 0.0030–0.0047 | 0.0061 |
| 16 | 0.0242 ↑ | 0.0158–0.0233 | 0.0321 ↑ | 0.0198–0.0291 | 0.0256 ↑ |
| 20 | 0.0146 | 0.0128–0.0267 | 0.0141 | 0.0128–0.0286 | 0.0117 ↓ |
| 24 | 0.0155 ↑ | 0.0072–0.0151 | 0.0162 ↑ | 0.0065–0.0146 | 0.0122 |
| sum of 7 layers | 0.0783 | 0.0697–0.0783 | 0.0821 | 0.0710–0.0796 | 0.0801 |

- H6 relies more on attention at layers 16 and 24, and in total. That fits a DeltaNet weakened by 2 constrained heads
  per layer.
- **Caution:** H4's "more reliance on layer 16" appears in H6 as well. With 5 seeds, a sixth model falls outside
  their [min, max] with probability ≈ 1/3 per layer by chance, so single-layer exceedances are weak evidence. This
  supports your D3 reading of H4's C-1 as a shift.

## 6. E7 phase B: G6 FAILS (`reports/E7_phaseB.md`)

**Run:** on the Spark, ≈ 8 GPU-h, interleaved with higher-priority work. The report came the same morning, ahead of the
≈ 19:00 estimate.
- Features ≈ 1.6 h.
- Training: V1 2.65 h and V2 2.6 h, the same budget.
- Scoring ≈ 1 h; reranking 11 min.

**G6, paired differences in two-way ranking accuracy (95% CI):**

| Comparison | T6, test | T6, OOD | Held-out generator, test |
|---|---|---|---|
| V2 − V0 | **−0.162** (−0.179 … −0.145) | **−0.184** (−0.210 … −0.155) | **+0.097** (+0.084 … +0.109) |
| V2 − V1 | +0.005 (−0.010 … +0.018) | −0.012 (−0.035 … +0.010) | **−0.025** (−0.032 … −0.020) |

**Ranking accuracy, gold first among all candidates** (test / OOD):
- V0 0.084 / 0.077;
- V1 **0.230** / **0.228**;
- V2 0.215 / 0.225.

MRR: V0 0.272, V1 0.438, V2 0.421 (test).

**Two-way ranking accuracy, test:**

| Type | V0 | V1 | V2 |
|---|---|---|---|
| T1 random | 0.992 | 0.997 | 0.997 |
| T2 in-batch, similar tokens | 0.973 | 0.994 | 0.992 |
| T3 nearest-neighbour document | 0.974 | 0.984 | 0.982 |
| T4 proposal samples | 0.425 | **0.651** | 0.631 |
| T5 same document, ≈ 200 tokens later | 0.943 | 0.956 | 0.957 |
| **T6 one name or number swapped (held out)** | **0.944** | 0.778 | 0.783 |
| **Held-out generator (`s1_5B_d`)** | 0.584 | **0.706** | 0.681 |

**Reranking proxy:** NLL of the next 32 gold tokens, given the context plus the block chosen from the 8 samples.

| Choice | Test |
|---|---|
| Gold block | 2.487 |
| Random sample | 3.264 |
| V0 | 3.268 |
| V1 | 3.280 |
| V2 | 3.275 |

V1 − V0 is +0.012 (+0.005 … +0.020). No score helps the continuation.

**V3:** α tuned on val is 0 for both heads, so V3 = V1 / V2.

**Reading:**
- The energy head is a good off-distribution detector, and it transfers to another model's samples.
- It is not a consistency checker: log p catches entity and number swaps far better.
- The N11 context features did not separate T3 / T5 in two-way scores.
- **For E8:** drop the trajectory features; if a consistency scorer is wanted, train it with T6-style negatives.

## 7. X1: SmolLM2 across training (`reports/X1_note.md`, `reports/X1_smollm2_table.md`)

**Within each series** (stable-phase intermediate checkpoints; probe_ood; last layer):

| Measure | 135M, 252B → 1.51T | 360M, 252B → 3.02T |
|---|---|---|
| μ_doc share | 0.189 → 0.187 | 0.199 → 0.186 |
| Lookahead gain (k = 1) | 0.0189 → 0.0186 | 0.0215 → 0.0205 (paired −0.0006 … −0.0010) |
| Influence distance, ood | 5.4 → 6.7 (CI includes 0) | 17.9 → 13.8 (CI includes 0) |

**Size at equal tokens** (360M − 135M):

| Tokens | Lookahead gain | Influence distance, ood |
|---|---|---|
| 252B | +0.0027 | +12.5 |
| 503B | +0.0020 | +11.5 |
| 1.01T | +0.0019 | +9.0 |
| 2.01T | +0.0029 | +7.3 |

All four rows exclude 0 for both measures.

**The decay checkpoint** (inferred), compared with each series' first checkpoint:
- share +0.013 (135M) / +0.019 (360M);
- lookahead gain −0.0011 / −0.0024.

The long-context stage adds a little more share (+0.007 / +0.009).

**Reading:**
- Lookahead depth and influence range are set by model size. More tokens at a fixed size do not deepen them.
- For TCELM, the one-token lookahead at 0.48B parameters is not an under-training artefact.
- Compare checkpoints within the same LR phase.
- **Caveat (D-064):** the intermediates have RoPE θ 1e4 and 2,048 positions; the finals passed a long-context stage.

## 8. EJ secondary measures (`reports/EJ_baseline_verdict.md`, addendum 13:10)

| Layer | μ_doc share, seed 0 (2.5B / 10B) | k = 1 increment | ρ(J), N7's fit |
|---|---|---|---|
| 14 | 0.052 / 0.052 | 0.0195 / 0.0179 | 0.265 / 0.253 |
| 18 | 0.061 / 0.060 | 0.0232 / 0.0221 | 0.287 / 0.283 |
| 22 | 0.121 / 0.132 | 0.0267 / 0.0266 | 0.286 / 0.287 |
| 26 | 0.180 / 0.194 | 0.0236 / 0.0236 | 0.255 / 0.257 |

- **DeltaNet layers:** they sit smoothly between their attention neighbours. The increment beyond k = 4 is ≈ 0.001.
  ρ(J) is in the gradient-like band (≤ 0.35) everywhere.
- **5B seeds 1–2:** at layers 24 and 28 they agree with seed 0 within 0.008 (share), 0.001 (increment) and 0.002 (ρ).
  Layer 20's share varies more (0.109 / 0.122 / 0.100).
- **Not computed:** the eigenvalue-split ranges and the operator-statistic CIs (they need new EJ code).
- **The call stands.**

## 9. Consolidated report (D7): `reports/TCELM_results_2026-12.md` (draft)

About 810 lines, written for a reader new to the project:
- summary;
- glossary;
- setup, with the noise floor and compute;
- descriptive findings, each labelled by replication level (one model / 5 seeds / 7 models);
- one verdict table (H1–H6, S1, S2, E4, E7, EJ);
- methods contributions: dose calibration, TE, single-seed error rates, pre-checks;
- open items, backlog, limits;
- an index of the detailed reports.

Every number cites its source file. It was drafted by a subagent from the committed reports. I checked the summary,
the verdict table, the head-start section and the open items against the sources, and I added X1. Discrepancies
between older sources that it surfaced are listed in §11.

## 10. Operations

**H100 (tcelm-a)** — in order:
1. **03:08** — start through the service account (the D6 test).
2. **03:09–03:36** — export check, then the LR-sweep exports fetched and verified.
3. **03:21** — code sync.
4. **03:29** — S1 launched.
5. **06:38** — queue done, then the final fetch.
6. **06:40** — VM stopped.

≈ 3.5 GPU-h in total, including ≈ 20 min before launch.

- **Sync incident (fixed before launch):** the first code sync carried the S2 subagent's uncommitted edits to the VM.
  Before setting the queue I restored the committed versions on the VM and removed the S2 files; the run records
  `dirty: false` at 65c3bac.
  - Rule from now on: sync only from a clean tree.
- **Shared filesystem:**
  - 32 GB free before S1.
  - S1 left its step-1,000 checkpoint (5.5 GB) and the 1B export (0.95 GB), with its rolling checkpoints pruned. So
    ≈ 25 GB is free now. This is an estimate: the VM is stopped.
  - S2's peak is ≈ 23 GB: 3 rolling checkpoints plus the stop-step checkpoint plus the export (Q3).

**Spark**, 03:00 → 13:06, in queue order:
- H6 post-run jobs;
- S1 GPU test and smoke (moved ahead of H6's descriptive jobs because they gated the H100);
- the S2 step-0 checks;
- C-1 on H6;
- seed 4's X5;
- E7 phase B (to 10:29);
- X1 (10:31–12:50);
- the EJ secondary measures (12:53–13:06).

It has been idle since 13:06.

**Prelude:** told at 10:30 that TCELM no longer needs the Spark for priority work. Its 25 lines stay paused until its
owner decides. It corrected my notice, which had quoted the superseded 3-checkpoint rule; D-066's rule (all 15
checkpoints while ≥ 500 GB is free) is now also in the queue file's comment.

**Monitoring:** one Spark completion (E7 v2 part 2) was missed by a watch at 07:49, with no consequence. The watch was
rebuilt with a single filter.

## 11. Errata and corrections since the 03:00 handout

1. **03:00 handout §6.2 (S-e):** "78% of the vocabulary types" belongs to decile 0 alone (38,235 types), not to the
   rarest 30% of target mass. An erratum is appended to that handout.
2. **03:00 handout §0/§3:** H4's X5 "inside the seed range at layers 16–24 with 4 seeds" is now, with 5 seeds, inside
   at 15–25, and below at 8–14 and 26–28. The "≈ 0.5× seed 0" in the H4 note is superseded (§4).
3. **H4 note:** it said the register "reads layer 16". Per the prereg and config, it reads the layer-14 output and
   writes at layer 15's input. Fixed.
4. **H6 note summary:** its X5 line was written before seed 4's X5 run; it now states the 5-seed result.
5. **S2 step-0:** the subagent's CPU estimate for A (+15%) is superseded by the GPU check (+7.2%).
6. **Older inconsistencies found while drafting D7, already settled by later amendments:**
   - run 1's MTP weight: 0.0239 in `E2_final.md` §1.1 against 0.0682 after N2 (run 1 never ran);
   - run 3's dose "3.3×" in the 12-04 pm handout, corrected to 2.0× (backbone, global batch) and 0.78× per micro-batch
     by D-053.

## 12. Decisions needed

| # | Question | Options | Recommendation |
|---|---|---|---|
| **Q1** | Which S2 variant launches? | **D at o 0.27** (full structure, +1.4%); **B** QK only (−1.6%); **A** as specified with the 2% rule waived for the VO half (+7.2%) | **D at o 0.27** (both halves, inside the rule) |
| **Q2** | S2's budget: S1 used ≈ 3.5 GPU-h, and S2 needs ≈ 3.2. The round would reach ≈ 6.7 against ≈ 6.1 committed | approve ≈ 0.6 GPU-h from the unused continuation headroom (the cap of ≈ 11 is unchanged); or run S2 only if it fits 6.1 (it does not) | approve the ≈ 0.6 |
| **Q3** | Disk for S2: ≈ 25 GB free (estimate) against an ≈ 23 GB peak | (a) delete the pilot's 3 rolling checkpoints now (16.5 GB). The export check passed; they are named only in the pilot's own logs (its saves, stops and its own resume), which I read as no dependency, but your D2 condition said "no run log refers to them", so I held; (b) run S2 with `ckpt_keep 2` (peak ≈ 17.5 GB); (c) both | **(a)**, and (b) as well if S2 qualifies and continues |
| Q4 | S1's small cost at 1B: test whether it persists to 2.5B? | no (recommended: the head start is gone, and the cost is small); or a continuation from step 1,000 (≈ 5 GPU-h, not approved) | no |
| Q5 | E7 after G6's failure | close E7; carry the guidance to E8 (no trajectory features; T6-style negatives for a consistency scorer) | close |
| Q6 | The Spark is idle (Prelude is paused by its owner). TCELM options for idle time | (a) H6 paired X5 (seed 0 with per-document curves, ≈ 50 min, optional); (b) EJ's eigenvalue-split ranges and CIs (new code, ≈ 20 min GPU); (c) leave it free for Prelude | (c); (a) only if you want H6 paired |
| Q7 | R1 (Monday rule) | it parks tomorrow and drops from the open items | as ruled |
| Q8 | The D7 consolidated report draft | review; changes or additions? | — |
| Q9 | S1's attention fingerprint (induction one layer deeper than seed 0) is a single-seed observation | leave it as descriptive (recommended), since other seeds have no 1B exports; resolving it would need new H100 runs | leave it |

## 13. Schedule

- **On Q1–Q3:**
  1. prereg amendment with S2's constants, then the S2 smoke on the Spark (≈ 17 min);
  2. the disk step;
  3. a clean-tree sync, then S2 on the H100 (≈ 3.2 GPU-h);
  4. the S2 verdict and fingerprints about 3.5 h after launch;
  5. the continuation (≈ 5 GPU-h, pre-approved) only if S2 qualifies; you are notified at its launch.
- **Otherwise idle,** apart from Prelude's jobs whenever its owner resumes them.
